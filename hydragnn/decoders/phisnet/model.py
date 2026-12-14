###########################################################################################
# PhiSNet block-wise equivariant matrix head for density matrices, around a PhiSNet backbone
# Reference: Unke et al., NeurIPS 2021 (references/phisnet/), Section 3.2, Equations 16-19, supplement S3.2
# Source: nablaDFT PhiSNet, nn/neural_network.py, MIT license, see hydragnn/models/backends/phisnet/LICENSE_nablaDFT.txt
# Ported by: Derek Wang
###########################################################################################

# Differences from the reference, all checked by examples/qmugs/phisnet_test.py:
#   - only the density matrix branch, no overlap, core Hamiltonian or energy branch
#   - each atom or atom pair computes only the output channels of its own element pair, with the
#     matching rows of the same weight matrix
#   - blocks are assembled directly in psi4 orbital order, a permutation of PhiSNet's order
#   - the neighbour sums run over the backbone's edges, which under phisnet_graph within_cutoff are the
#     pairs whose radial functions are not exactly zero

import bisect
import logging
import math

import torch
import torch.nn.functional as F
from torch.nn import Linear, Module, ModuleList

from hydragnn.decoders.schur.losses import elementwise_residual
from hydragnn.decoders.schur.model import dense_from_padded_target, trace_normalize
from hydragnn.models.phisnet_stack import PhiSNetStack
from hydragnn.models.backends.phisnet.layers import (
    PairMixing,
    ResidualStack,
    SphericalLinear,
    Swish,
    intra_molecule_pairs,
    unpack_degrees,
)

# psi4 position of the function with PhiSNet order index k is PSI4_POSITION[l][k]; psi4 orders pure
# functions as m = 0, +1, -1, +2, -2 and PhiSNet as m = -l, ..., l; no signs change (phisnet_test.py, T1)
PSI4_POSITION = {0: [0], 1: [2, 0, 1], 2: [4, 2, 0, 1, 3]}


def compute_matrix_irreps(orbitals_i, orbitals_j, irreps, number_L):
    '''assign one output channel to each (element i, element j, shell i, shell j, degree), as in the reference'''
    for n_i, (z_i, l_i) in enumerate(orbitals_i):
        for n_j, (z_j, l_j) in enumerate(orbitals_j):
            for L in range(abs(l_i - l_j), l_i + l_j + 1):
                key = (z_i, z_j, n_i, n_j, L)
                if key not in irreps:
                    irreps[key] = number_L[L]
                    number_L[L] += 1
    return irreps, number_L


class PhiSNetMatrixModel(Module):
    '''PhiSNet backbone plus the block-wise construction of the density matrix'''

    # the training loop passes the batch to loss() as data= only for models that declare this
    loss_accepts_data = True

    def __init__(
        self,
        backbone,
        species_orbitals,
        target: str = 'total',
        loss: str = 'entrywise',
        trace_normalization: bool = False,
        num_residual_pc: int = 1,
        num_residual_pn: int = 1,
        num_residual_ii: int = 1,
        num_residual_ij: int = 1,
        num_residual_full_ii: int = 2,
        num_residual_full_ij: int = 2,
        triplet_chunk_size: int = 200000,
    ):
        super().__init__()
        if not isinstance(backbone, PhiSNetStack):
            raise ValueError(f'the PhiSNet matrix head needs a PhiSNet backbone, got {type(backbone).__name__}')
        if target not in ('total', 'delta'):
            raise ValueError(f"target must be 'total' or 'delta', got {target}")
        if loss not in ('entrywise', 'frobenius'):
            raise ValueError(f"loss must be 'entrywise' or 'frobenius', got {loss}")
        # the output layers start at zero, so a total target starts at the zero matrix, whose electron count is zero
        if trace_normalization and target != 'delta':
            raise ValueError("trace_normalization requires target='delta': the initial total prediction is the zero matrix")
        if loss == 'entrywise':
            elementwise_residual(backbone.loss_function_type) # raises for anything but mae and mse

        self.backbone = backbone
        self.target = target
        self.loss_type = loss
        self.trace_normalization = bool(trace_normalization)
        self.triplet_chunk_size = int(triplet_chunk_size)

        # the backbone's own heads are never called; frozen so DDP does not wait for their gradients
        self.backbone.heads_NN.requires_grad_(False)
        self.backbone.graph_shared.requires_grad_(False)

        # species and their shells, for example {6: [0, 0, 0, 1, 1, 2]} for def2-SVP carbon
        self.species_orbitals = {int(z): [int(l) for l in ls] for z, ls in species_orbitals.items()}
        self.species = sorted(self.species_orbitals)
        max_l = max(max(ls) for ls in self.species_orbitals.values())
        if max_l > 2:
            raise ValueError('the psi4 orbital order is implemented for s, p and d shells only')
        order = backbone.max_ell
        if order < max_l:
            raise ValueError(f'max_ell={order} is below the largest angular momentum {max_l} of the basis')
        if order < 2 * max_l:
            logging.warning(
                'PhiSNet matrix head: max_ell=%d is below twice the largest angular momentum %d of the basis; '
                'the reference code recommends at least twice', order, max_l,
            )
        self.order = order
        self.order_out = 2 * max_l
        num_features = backbone.hidden_dim
        num_basis_functions = backbone.num_radial
        cg = backbone.clebsch_gordan

        # Section 3.2: central and neighbour features, then diagonal and pair features
        self.residual_pc = ResidualStack(num_residual_pc, order, num_features, cg)
        self.residual_pn = ResidualStack(num_residual_pn, order, num_features, cg)
        self.radial_ii = ModuleList([Linear(num_basis_functions, num_features, bias=False) for L in range(order + 1)])
        self.radial_ij = ModuleList([Linear(num_basis_functions, num_features, bias=False) for L in range(order + 1)])
        self.mix_ij = PairMixing(order, order, order, num_basis_functions, num_features, cg)
        self.residual_ii = ResidualStack(num_residual_ii, order, num_features, cg)
        self.residual_ij = ResidualStack(num_residual_ij, order, num_features, cg)
        self.residual_full_ii = ResidualStack(num_residual_full_ii, order, num_features, cg)
        self.residual_full_ij = ResidualStack(num_residual_full_ij, order, num_features, cg)
        self.activation_full_ii = Swish(num_features)
        self.activation_full_ij = Swish(num_features)
        for L in range(order + 1):
            torch.nn.init.orthogonal_(self.radial_ii[L].weight)
            torch.nn.init.orthogonal_(self.radial_ij[L].weight)

        # output channels, counted over every species for diagonal blocks and every ordered species pair,
        # the same element included, for off-diagonal blocks
        orbitals = {z: [(z, l) for l in self.species_orbitals[z]] for z in self.species}
        self.irreps_ii, number_ii = {}, [0] * (self.order_out + 1)
        for z in self.species:
            self.irreps_ii, number_ii = compute_matrix_irreps(orbitals[z], orbitals[z], self.irreps_ii, number_ii)
        self.irreps_ij, number_ij = {}, [0] * (self.order_out + 1)
        for z_i in self.species:
            for z_j in self.species:
                self.irreps_ij, number_ij = compute_matrix_irreps(orbitals[z_i], orbitals[z_j], self.irreps_ij, number_ij)
        self.output_full_ii = SphericalLinear(order, num_features, self.order_out, max(number_ii), cg, zero_init=True)
        self.output_full_ij = SphericalLinear(order, num_features, self.order_out, max(number_ij), cg, zero_init=True)
        logging.info(
            'PhiSNet matrix head: species %s, output channels per degree, diagonal %s, off-diagonal %s',
            self.species, number_ii, number_ij,
        )

        # per element pair, the channels to read and the fixed map from those irreps to the block
        self.pair_types = []
        for z_i in self.species:
            for z_j in self.species:
                self.pair_types.append((z_i, z_j))
        for z in self.species:
            self._register_block_map(f'ii_{z}', orbitals[z], orbitals[z], self.irreps_ii, cg)
        for z_i, z_j in self.pair_types:
            self._register_block_map(f'ij_{z_i}_{z_j}', orbitals[z_i], orbitals[z_j], self.irreps_ij, cg)

        # per-species orbital tables in psi4 order, for checking the orbital metadata of every batch
        num_functions = torch.zeros(119, dtype=torch.int64)
        max_functions = max(sum(2 * l + 1 for l in ls) for ls in self.species_orbitals.values())
        shell_table = torch.full((119, max_functions), -1, dtype=torch.int64)
        l_table = torch.full((119, max_functions), -1, dtype=torch.int64)
        within_table = torch.full((119, max_functions), -1, dtype=torch.int64)
        for z, ls in self.species_orbitals.items():
            position = 0
            for shell, l in enumerate(ls):
                for w in range(2 * l + 1):
                    shell_table[z, position], l_table[z, position], within_table[z, position] = shell, l, w
                    position += 1
            num_functions[z] = position
        self.register_buffer('num_functions', num_functions, persistent=False)
        self.register_buffer('shell_table', shell_table, persistent=False)
        self.register_buffer('l_table', l_table, persistent=False)
        self.register_buffer('within_table', within_table, persistent=False)

        self.to(device=next(backbone.parameters()).device)

    def _register_block_map(self, name: str, orbitals_i, orbitals_j, irreps, cg):
        '''channels per degree and the map of shape (rows, columns, irreps) from channel irreps to the block'''

        # Equation 19: a shell-pair block is the sum over degrees L of sqrt(2L + 1) times the Clebsch-Gordan expansion of one irrep
        # irrep columns are ordered by degree, then by channel in key order, then by order m
        start_i = [sum(2 * l + 1 for _, l in orbitals_i[:n]) for n in range(len(orbitals_i))]
        start_j = [sum(2 * l + 1 for _, l in orbitals_j[:n]) for n in range(len(orbitals_j))]
        rows = sum(2 * l + 1 for _, l in orbitals_i)
        cols = sum(2 * l + 1 for _, l in orbitals_j)

        keys_by_degree = [[] for L in range(self.order_out + 1)]
        for n_i, (z_i, l_i) in enumerate(orbitals_i):
            for n_j, (z_j, l_j) in enumerate(orbitals_j):
                for L in range(abs(l_i - l_j), l_i + l_j + 1):
                    keys_by_degree[L].append((z_i, z_j, n_i, n_j, L))

        num_columns = sum((2 * L + 1) * len(keys) for L, keys in enumerate(keys_by_degree))
        block_map = torch.zeros(rows, cols, num_columns, dtype=torch.get_default_dtype())
        column = 0
        for L, keys in enumerate(keys_by_degree):
            channels = torch.tensor([irreps[key] for key in keys], dtype=torch.int64)
            self.register_buffer(f'channels_{name}_{L}', channels, persistent=False)
            for (_, _, n_i, n_j, _) in keys:
                l_i, l_j = orbitals_i[n_i][1], orbitals_j[n_j][1]
                coefficients = math.sqrt(2 * L + 1) * cg(l_i, l_j, L).to(block_map.dtype).cpu() # (2l_i + 1, 2l_j + 1, 2L + 1)
                row_index = torch.tensor([start_i[n_i] + p for p in PSI4_POSITION[l_i]])
                col_index = torch.tensor([start_j[n_j] + p for p in PSI4_POSITION[l_j]])
                block_map[row_index[:, None], col_index[None, :], column:column + 2 * L + 1] = coefficients
                column += 2 * L + 1
        assert column == num_columns
        self.register_buffer(f'block_map_{name}', block_map, persistent=False)

    def _blocks(self, name: str, features, output_layer):
        '''blocks of shape (n, rows, columns) from output features of n atoms or pairs of one element pair'''
        irreps = []
        for L in range(self.order_out + 1):
            channels = getattr(self, f'channels_{name}_{L}')
            if channels.numel() == 0:
                continue
            weight = output_layer.linear[L].weight[channels] # (channels, F)
            bias = output_layer.linear[L].bias[channels] if L == 0 else None
            values = F.linear(features[L], weight, bias) # (n, 2L + 1, channels)
            irreps.append(values.transpose(1, 2).reshape(values.shape[0], -1))
        irreps = torch.cat(irreps, dim=1) # (n, columns of the block map)
        return torch.einsum('pc,abc->pab', irreps, getattr(self, f'block_map_{name}'))

    def __getattr__(self, name):
        # delegate what the wrapper does not define to the backbone, as SchurDecoderModel does
        try:
            return super().__getattr__(name)
        except AttributeError:
            pass
        if name == 'backbone':
            raise AttributeError(name)
        return getattr(self.backbone, name)

    def pair_features(self, f, pos, batch, edge_index, edge_rbf):
        '''diagonal features of every atom and pair features of every ordered atom pair, Equations 16-18'''
        idx_j, idx_i = edge_index[0], edge_index[1]
        num_atoms = int(pos.shape[0])

        fpc = self.residual_pc(f)
        fpn = self.residual_pn(f)

        # Equation 17: central features plus radial-weighted neighbour features
        fii = [fpc[L].index_add(0, idx_i, self.radial_ii[L](edge_rbf) * fpn[L][idx_j]) for L in range(self.order + 1)]
        fii = self.residual_ii(fii)

        # Equation 18: pairmix of the two central features, for every ordered pair, also beyond the cutoff
        pair_i, pair_j = intra_molecule_pairs(batch)
        distance = torch.linalg.norm(pos[pair_j] - pos[pair_i], dim=-1, keepdim=True) # (P, 1)
        pair_rbf = self.backbone.radial_basis_functions(distance).unsqueeze(1) # (P, 1, K)
        fij = self.mix_ij([x[pair_i] for x in fpc], [x[pair_j] for x in fpc], pair_rbf)

        # Equation 18, second term: for pair (i, j), the sum over edges (i, k) with k not equal to j, taken
        # literally over triplets in chunks of at most triplet_chunk_size
        fpn_edges = [self.radial_ij[L](edge_rbf) * fpn[L][idx_j] for L in range(self.order + 1)] # (E, 2L + 1, F)
        edge_order = torch.argsort(idx_i, stable=True)
        degree = torch.bincount(idx_i, minlength=num_atoms) # (num_atoms,)
        edge_start = torch.cumsum(degree, dim=0) - degree # (num_atoms,), first edge of each receiver in edge_order
        triplets_per_pair = degree[pair_i] # (P,), including the edge (i, j) itself, removed below
        cumulative = torch.cumsum(triplets_per_pair, dim=0).tolist()
        num_pairs = int(pair_i.shape[0])
        low = 0
        while low < num_pairs:
            done = cumulative[low - 1] if low > 0 else 0
            # the largest range of pairs whose triplets fit in one chunk, at least one pair
            high = max(bisect.bisect_right(cumulative, done + self.triplet_chunk_size), low + 1)
            counts = triplets_per_pair[low:high]
            local_pair = torch.repeat_interleave(torch.arange(high - low, device=pos.device), counts)
            offset = torch.arange(int(counts.sum()), device=pos.device)
            offset = offset - torch.repeat_interleave(torch.cumsum(counts, dim=0) - counts, counts)
            edge = edge_order[edge_start[pair_i[low:high]][local_pair] + offset]
            keep = idx_j[edge] != pair_j[low:high][local_pair]
            target = low + local_pair[keep]
            fij = [fij[L].index_add(0, target, fpn_edges[L][edge[keep]]) for L in range(self.order + 1)]
            low = high
        fij = self.residual_ij(fij)
        return fii, fij, pair_i, pair_j

    def forward(self, data):
        v, G, equiv_node_feat, conv_args = self.backbone.encode(data)
        num_atoms = int(data.pos.shape[0])
        width = (self.order + 1) ** 2
        assert equiv_node_feat.shape == (num_atoms, 2, width, self.backbone.hidden_dim)
        f = unpack_degrees(equiv_node_feat[:, 1], self.order)
        batch = self.backbone.batch_vector(data)
        Z = self.backbone.atomic_numbers(data)

        fii, fij, pair_i, pair_j = self.pair_features(f, data.pos, batch, conv_args['edge_index'], conv_args['edge_rbf'])
        out_ii = self.residual_full_ii(fii)
        out_ii = self.output_full_ii.mixing([self.activation_full_ii(out_ii[0])] + out_ii[1:])
        out_ij = self.residual_full_ij(fij)
        out_ij = self.output_full_ij.mixing([self.activation_full_ij(out_ij[0])] + out_ij[1:])

        # orbital bookkeeping: check the metadata of every atom against the species table
        sizes = data.density_matrix_dim.reshape(-1).to(torch.int64) # (num_graphs,)
        num_graphs = int(sizes.shape[0])
        functions_per_atom = self.num_functions[Z] # (num_atoms,)
        assert bool((functions_per_atom > 0).all()), 'a molecule contains a species missing from species_orbitals'
        atom_of_orbital = torch.repeat_interleave(torch.arange(num_atoms, device=Z.device), functions_per_atom)
        atom_first_orbital = torch.cumsum(functions_per_atom, dim=0) - functions_per_atom # (num_atoms,), over the batch
        within_atom = torch.arange(atom_of_orbital.shape[0], device=Z.device) - atom_first_orbital[atom_of_orbital]
        counts = torch.bincount(batch, minlength=num_graphs)
        first_atom = torch.cumsum(counts, dim=0) - counts # (num_graphs,)
        orbital_ptr = torch.cumsum(sizes, dim=0) - sizes # (num_graphs,)
        assert int(atom_of_orbital.shape[0]) == int(sizes.sum()), 'orbital count of the species table differs from density_matrix_dim'
        expected = {
            'orbital_to_atom': atom_of_orbital - first_atom[batch[atom_of_orbital]],
            'orbital_shell': self.shell_table[Z[atom_of_orbital], within_atom],
            'orbital_angular_momentum': self.l_table[Z[atom_of_orbital], within_atom],
            'orbital_within_shell': self.within_table[Z[atom_of_orbital], within_atom],
        }
        for name, values in expected.items():
            stored = getattr(data, name).reshape(-1).to(torch.int64)
            assert torch.equal(stored, values), f'{name} of the batch differs from species_orbitals'
        local_start = atom_first_orbital - orbital_ptr[batch] # (num_atoms,), first orbital of each atom in its molecule

        # blocks of every atom and atom pair, written once each into one flat buffer of all molecules
        flat_offset = torch.cumsum(sizes * sizes, dim=0) - sizes * sizes # (num_graphs,)
        indices, values = [], []

        def place(blocks, atoms_i, atoms_j):
            rows = torch.arange(blocks.shape[1], device=blocks.device)
            cols = torch.arange(blocks.shape[2], device=blocks.device)
            molecule = batch[atoms_i]
            n = sizes[molecule][:, None, None]
            row = local_start[atoms_i][:, None, None] + rows[None, :, None]
            col = local_start[atoms_j][:, None, None] + cols[None, None, :]
            indices.append((flat_offset[molecule][:, None, None] + row * n + col).reshape(-1))
            values.append(blocks.reshape(-1))

        for z in self.species:
            atoms = torch.nonzero(Z == z).reshape(-1)
            if atoms.numel() > 0:
                place(self._blocks(f'ii_{z}', [x[atoms] for x in out_ii], self.output_full_ii), atoms, atoms)
        Z_i, Z_j = Z[pair_i], Z[pair_j]
        for z_i, z_j in self.pair_types:
            pairs = torch.nonzero((Z_i == z_i) & (Z_j == z_j)).reshape(-1)
            if pairs.numel() > 0:
                blocks = self._blocks(f'ij_{z_i}_{z_j}', [x[pairs] for x in out_ij], self.output_full_ij)
                place(blocks, pair_i[pairs], pair_j[pairs])
        indices = torch.cat(indices)
        values = torch.cat(values)
        total = int((sizes * sizes).sum())
        assert indices.shape[0] == total and int(torch.bincount(indices, minlength=total).min()) == 1, (
            'the atom blocks do not cover every matrix entry exactly once'
        )
        flat = torch.zeros(total, dtype=values.dtype, device=values.device).index_put((indices,), values)

        targets = data.y.reshape(num_graphs, -1)
        promolecular_rows = None
        if hasattr(data, 'promolecular_upper_triangle'):
            promolecular_rows = data.promolecular_upper_triangle.reshape(num_graphs, -1)
        elif self.target == 'delta':
            raise ValueError(
                "target='delta' needs the promolecular matrix in the batch; preprocess with "
                '--density_matrix_delta so promolecular_upper_triangle is stored'
            )
        if self.trace_normalization and not (hasattr(data, 'overlap_upper_triangle') and hasattr(data, 'n_electrons')):
            raise ValueError('trace_normalization needs overlap_upper_triangle and n_electrons in the batch')

        predicted, matrices, promolecular_matrices, trace_scales = [], [], [], []
        for graph in range(num_graphs):
            n_basis = int(sizes[graph])
            low = int(flat_offset[graph])
            half = flat[low:low + n_basis * n_basis].reshape(n_basis, n_basis)
            output = half + half.T # symmetrization after Equation 19, symmetric by construction

            # As in SchurDecoderModel: in the QMugs pipeline the promolecular matrix is stored exactly when
            # the stored target is the delta against it, so the total is rebuilt here
            density_matrix = dense_from_padded_target(targets[graph], n_basis).to(output.dtype)
            promolecular = None
            if promolecular_rows is not None:
                promolecular = dense_from_padded_target(promolecular_rows[graph], n_basis).to(output.dtype)
                density_matrix = density_matrix + promolecular
            D_hat = output + promolecular if self.target == 'delta' else output

            trace_scale = None
            if self.trace_normalization:
                overlap_rows = data.overlap_upper_triangle.reshape(num_graphs, -1)
                overlap = dense_from_padded_target(overlap_rows[graph], n_basis).to(D_hat.dtype)
                D_hat, trace_scale = trace_normalize(D_hat, overlap, data.n_electrons.reshape(-1)[graph].to(D_hat.dtype))

            predicted.append(D_hat)
            matrices.append(density_matrix)
            promolecular_matrices.append(promolecular)
            trace_scales.append(trace_scale)

        pred = {
            'graph_index': list(range(num_graphs)),
            'D_hat': predicted,
            'D': matrices,
            'promolecular': promolecular_matrices,
        }
        if self.trace_normalization:
            pred['trace_scale'] = trace_scales
        return pred

    def loss(
        self,
        pred,
        value,
        head_index=None,
        mask=None,
        mask_loc=None,
        target_dim=None,
        use_padding_mask=False,
        data=None,
    ):
        '''entrywise or squared Frobenius loss of the total density matrix, averaged over molecules'''

        # the signature matches Base.loss; the target is built from the batch in forward()
        del value, head_index, mask, mask_loc, target_dim, use_padding_mask

        molecule_losses = []
        for D_hat, density_matrix in zip(pred['D_hat'], pred['D']):
            # the error of the total equals the error of the delta, so one form covers both targets
            error = D_hat - density_matrix
            if self.loss_type == 'entrywise':
                molecule_losses.append(elementwise_residual(self.backbone.loss_function_type)(error).mean())
            else:
                molecule_losses.append((error ** 2).sum())
        base = torch.stack(molecule_losses).mean()

        total = base
        report = {'supervised.reconstruction': {'raw': base.detach(), 'weight': 1.0, 'weighted': base.detach()}}
        composite_loss = getattr(self.backbone, 'composite_loss', None)
        if data is not None and composite_loss is not None:
            extra, extra_report = composite_loss(pred, data, self)
            if extra is not None:
                total = total + extra
            report.update(extra_report)
        self.last_loss_components = report
        return total, [base]

    def __str__(self):
        return 'PhiSNetMatrixModel(' + str(self.backbone) + ')'
