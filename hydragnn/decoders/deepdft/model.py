###########################################################################################
# DeepDFT density model: a HydraGNN backbone plus the DeepDFT probe decoder, trained on the
# electron density at probe points sampled from each molecule's grid
# References: Joergensen and Bhowmik, npj Comput. Mater. 8, 183 (2022) and the NeurIPS 2020 workshop
# paper, references/deepdft/; training settings from deepdft_code/runner.py
# Author: Derek Wang
#
# The grid of a molecule is psi4's cube grid (CubicScalarGrid::build_grid, archived
# references/csg.cc): the atoms' bounding box plus an overage on each side, at a fixed spacing.
# The target at a probe is the exact density of the stored density matrix in the stored basis.
# Units: positions in Angstrom and densities in electrons per cubic Angstrom, as in the reference;
# the grid and the basis functions are evaluated in bohr.
###########################################################################################

import logging
import math
import os
import zlib

import torch
import torch.distributed as dist
from torch.nn import Module

from hydragnn.decoders.deepdft.probe import EquivariantProbeModel, InvariantProbeModel
from hydragnn.decoders.schur.model import dense_from_padded_target
from hydragnn.domain_losses.electron_density import basis_values, load_basis_table
from hydragnn.models.backends.deepdft.layers import BOHR_IN_ANGSTROM, edge_vectors, pairs_within_cutoff

ANGSTROM_TO_BOHR = 1.0 / BOHR_IN_ANGSTROM
# electrons per cubic bohr to electrons per cubic Angstrom
PER_CUBIC_BOHR_TO_PER_CUBIC_ANGSTROM = ANGSTROM_TO_BOHR ** 3

_TRAIN_GENERATORS = {} # training probe generators, by device and seed


def cube_grid(atom_positions_bohr, spacing: float, overage: float):
    '''psi4 cube grid of one molecule: origin in bohr and number of points along each axis'''
    # literal transcription of CubicScalarGrid::build_grid in double precision; the grid has N + 1
    # points along an axis, from the origin in steps of the spacing
    positions = atom_positions_bohr.detach().to('cpu', torch.float64).tolist()
    origin = []
    num_points = []
    for k in range(3):
        coordinates = [p[k] for p in positions]
        x_min, x_max = min(coordinates), max(coordinates)
        n = int((x_max - x_min + 2.0 * overage) / spacing)
        if spacing * float(n) < (x_max - x_min + 2.0 * overage):
            n += 1
        origin.append(x_min - (spacing * float(n) - (x_max - x_min)) / 2.0)
        num_points.append(n + 1)
    return origin, num_points


def grid_points(origin, num_points, spacing: float, flat_index):
    '''bohr positions of shape (n, 3) of grid points given by flat indices, z fastest as in a cube file'''
    nx, ny, nz = num_points
    if flat_index.numel() > 0:
        assert int(flat_index.min()) >= 0 and int(flat_index.max()) < nx * ny * nz
    i = torch.div(flat_index, ny * nz, rounding_mode='floor')
    j = torch.div(flat_index - i * ny * nz, nz, rounding_mode='floor')
    k = flat_index - i * ny * nz - j * nz
    index = torch.stack([i, j, k], dim=1).to(torch.float64) # (n, 3)
    origin = torch.tensor(origin, dtype=torch.float64, device=flat_index.device) # (3,)
    return origin[None, :] + spacing * index


def molecule_slices(data):
    '''atom and orbital ranges of every molecule of the batch, as two lists of (low, high)'''
    sizes = data.density_matrix_dim.reshape(-1).to(torch.int64).tolist()
    node_ptr = getattr(data, 'ptr', None)
    if node_ptr is None:
        node_ptr = [0, int(data.pos.shape[0])]
    else:
        node_ptr = node_ptr.tolist()
    assert len(node_ptr) == len(sizes) + 1
    orbital_ptr = [0]
    for size in sizes:
        orbital_ptr.append(orbital_ptr[-1] + size)
    atoms = [(node_ptr[g], node_ptr[g + 1]) for g in range(len(sizes))]
    orbitals = [(orbital_ptr[g], orbital_ptr[g + 1]) for g in range(len(sizes))]
    return atoms, orbitals


def true_density_matrix(data, graph: int, stored_target: str):
    '''true total density matrix of one molecule in float64, of shape (n_basis, n_basis)'''
    num_graphs = int(data.density_matrix_dim.reshape(-1).shape[0])
    n_basis = int(data.density_matrix_dim.reshape(-1)[graph])
    target = dense_from_padded_target(data.y.reshape(num_graphs, -1)[graph], n_basis).to(torch.float64)
    if stored_target == 'total':
        return target
    # the stored target is the total minus the promolecular matrix
    promolecular = dense_from_padded_target(data.promolecular_upper_triangle.reshape(num_graphs, -1)[graph], n_basis)
    return target + promolecular.to(torch.float64)


def true_density_at_points(data, graph: int, points_bohr, stored_target: str, table, point_chunk: int = 2048):
    '''exact density of the stored density matrix of one molecule at points in bohr, electrons per cubic Angstrom'''
    atoms, orbitals = molecule_slices(data)
    atom_low, atom_high = atoms[graph]
    orbital_low, orbital_high = orbitals[graph]
    D = true_density_matrix(data, graph, stored_target) # (n_basis, n_basis)
    atom_positions = data.pos[atom_low:atom_high].to(torch.float64) * ANGSTROM_TO_BOHR # (n_atoms, 3)
    density = torch.empty(points_bohr.shape[0], dtype=torch.float64, device=points_bohr.device) # (n_points,)
    # phi has n_points rows, so the points are processed in chunks to bound memory
    for start in range(0, int(points_bohr.shape[0]), point_chunk):
        stop = min(start + point_chunk, int(points_bohr.shape[0]))
        phi = basis_values(
            points_bohr[start:stop],
            atom_positions,
            data.atomic_numbers[atom_low:atom_high].reshape(-1),
            data.orbital_to_atom[orbital_low:orbital_high],
            data.orbital_angular_momentum[orbital_low:orbital_high],
            data.orbital_within_shell[orbital_low:orbital_high],
            data.orbital_shell[orbital_low:orbital_high],
            table,
            point_chunk=point_chunk,
            dtype=torch.float64,
        ) # (n_chunk, n_basis)
        density[start:stop] = torch.sum((phi @ D) * phi, dim=-1)
    return density * PER_CUBIC_BOHR_TO_PER_CUBIC_ANGSTROM


def conformer_seed(seed: int, chembl_id, conformer_id) -> int:
    '''seed of the evaluation probes of one conformer, from its identifiers, so it does not depend on the batch'''
    key = f'{chembl_id}_conf_{conformer_id}'.encode()
    return (int(seed) * 1000003 + zlib.crc32(key)) % (2 ** 62)


def _training_generator(device, seed: int):
    '''one probe generator per device and seed for training, offset by the rank so ranks draw different probes'''
    key = (str(device), seed)
    if key not in _TRAIN_GENERATORS:
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + rank)
        _TRAIN_GENERATORS[key] = generator
    return _TRAIN_GENERATORS[key]


class DeepDFTDensityModel(Module):
    '''HydraGNN backbone plus the DeepDFT probe decoder'''

    def __init__(
        self,
        backbone,
        variant: str,
        stored_target: str,
        basis_table: str,
        cutoff: float = 4.0,
        num_radial: int = 30,
        gaussian_step: float = 0.1,
        train_probes: int = 1000,
        eval_probes: int = 5000,
        grid_spacing_bohr: float = 0.2,
        grid_overage_bohr: float = 4.0,
        seed: int = 0,
        point_chunk: int = 2048,
    ):
        super().__init__()
        from hydragnn.models.base import Base
        from hydragnn.models.deepdft_stack import DeepDFTPaiNNStack, DeepDFTSchNetStack
        from hydragnn.models.painn_stack import PAINNStack

        if not isinstance(backbone, Base):
            raise ValueError(f'the DeepDFT decoder needs a HydraGNN Base backbone, got {type(backbone).__name__}')
        # encode_layer_states repeats the encoder half of Base.forward, so a stack that overrides
        # forward would hand back states that differ from what its own forward computes
        if type(backbone).forward is not Base.forward:
            raise ValueError(f'{type(backbone).__name__} overrides Base.forward; the DeepDFT decoder cannot read its layers')
        if variant not in ('invariant', 'equivariant'):
            raise ValueError(f"DeepDFTDecoder.variant must be 'invariant' or 'equivariant', got {variant}")
        if variant == 'equivariant' and not isinstance(backbone, (DeepDFTPaiNNStack, PAINNStack)):
            raise ValueError(
                f'the equivariant probe needs per-layer vector features of shape (atoms, 3, hidden_dim); '
                f'{type(backbone).__name__} does not provide them; use DeepDFTPaiNN or PAINN'
            )
        if stored_target not in ('delta', 'total'):
            raise ValueError(f"DeepDFTDecoder.stored_target must be 'delta' or 'total', got {stored_target}")
        if not os.path.isfile(basis_table):
            raise ValueError(f'DeepDFTDecoder.basis_table {basis_table} does not exist')
        # the reference uses one cutoff and one edge expansion for atoms and probes
        if isinstance(backbone, (DeepDFTPaiNNStack, DeepDFTSchNetStack)) and float(cutoff) != backbone.radius:
            raise ValueError(f'DeepDFTDecoder.cutoff {cutoff} differs from the backbone radius {backbone.radius}')
        if isinstance(backbone, DeepDFTSchNetStack) and float(gaussian_step) != backbone.gaussian_expansion_step:
            raise ValueError('DeepDFTDecoder.gaussian_step differs from the backbone deepdft_gaussian_step')
        if isinstance(backbone, DeepDFTPaiNNStack) and int(num_radial) != backbone.distance_embedding_size:
            raise ValueError('DeepDFTDecoder.num_radial differs from the backbone num_radial')

        self.backbone = backbone
        self.variant = variant
        self.stored_target = stored_target
        self.basis_table = basis_table
        self.cutoff = float(cutoff)
        self.train_probes = int(train_probes)
        self.eval_probes = int(eval_probes)
        self.grid_spacing_bohr = float(grid_spacing_bohr)
        self.grid_overage_bohr = float(grid_overage_bohr)
        self.seed = int(seed)
        self.point_chunk = int(point_chunk)

        # the backbone's own multihead decoder is never called; freezing it keeps its parameters
        # out of DDP's bookkeeping, as for the Schur decoder
        self.backbone.heads_NN.requires_grad_(False)
        self.backbone.graph_shared.requires_grad_(False)

        # the reference ties the probe state size and the number of probe steps to the atom model
        hidden_dim = int(backbone.hidden_dim)
        num_layers = int(backbone.num_conv_layers)
        if variant == 'invariant':
            self.probe_model = InvariantProbeModel(num_layers, hidden_dim, self.cutoff, float(gaussian_step))
        else:
            self.probe_model = EquivariantProbeModel(num_layers, hidden_dim, self.cutoff, int(num_radial))
        logging.info(
            'DeepDFT decoder: %s probes on %s, %d steps of size %d, cutoff %.6f Angstrom; %d training and %d '
            'evaluation probes per molecule from a %.3f bohr grid with %.3f bohr overage; stored target %s',
            variant, type(backbone).__name__, num_layers, hidden_dim, self.cutoff, self.train_probes,
            self.eval_probes, self.grid_spacing_bohr, self.grid_overage_bohr, stored_target,
        )
        self.to(device=next(backbone.parameters()).device)

    def __getattr__(self, name):
        # delegate anything the wrapper does not define to the backbone, so the training loop keeps
        # finding num_heads, head_dims, var_output and the rest, as for SchurDecoderModel
        try:
            return super().__getattr__(name)
        except AttributeError:
            pass
        if name == 'backbone':
            raise AttributeError(name)
        return getattr(self.backbone, name)

    def molecule_grid(self, data, graph: int):
        '''origin in bohr and number of points along each axis of one molecule's grid'''
        atoms, _ = molecule_slices(data)
        low, high = atoms[graph]
        positions = data.pos[low:high].to(torch.float64) * ANGSTROM_TO_BOHR
        return cube_grid(positions, self.grid_spacing_bohr, self.grid_overage_bohr)

    def sample_probes(self, data):
        '''flat grid indices of shape (num_probes,) and molecule index of every probe'''
        # uniform over the grid points with replacement, as np.random.randint in the reference;
        # fresh in training, and in evaluation fixed by each conformer's identifiers
        num_graphs = int(data.density_matrix_dim.reshape(-1).shape[0])
        device = data.pos.device
        # one string for a single unbatched molecule, a list of strings for a batch
        chembl_ids = [data.chembl_id] if isinstance(data.chembl_id, str) else list(data.chembl_id)
        conformer_ids = [data.conformer_id] if isinstance(data.conformer_id, str) else list(data.conformer_id)
        assert len(chembl_ids) == num_graphs == len(conformer_ids)
        indices = []
        batches = []
        for graph in range(num_graphs):
            _, num_points = self.molecule_grid(data, graph)
            total = num_points[0] * num_points[1] * num_points[2]
            if self.training:
                generator = _training_generator(device, self.seed)
                count = self.train_probes
            else:
                generator = torch.Generator(device=device)
                generator.manual_seed(conformer_seed(self.seed, chembl_ids[graph], conformer_ids[graph]))
                count = self.eval_probes
            indices.append(torch.randint(total, (count,), generator=generator, device=device))
            batches.append(torch.full((count,), graph, dtype=torch.long, device=device))
        return torch.cat(indices), torch.cat(batches)

    def probe_positions(self, data, grid_index, probe_batch):
        '''Angstrom positions of shape (num_probes, 3) of the probes, in the dtype of data.pos'''
        positions = torch.empty((grid_index.shape[0], 3), dtype=torch.float64, device=grid_index.device)
        for graph in torch.unique(probe_batch).tolist():
            mask = probe_batch == graph
            origin, num_points = self.molecule_grid(data, graph)
            positions[mask] = grid_points(origin, num_points, self.grid_spacing_bohr, grid_index[mask])
        return (positions * BOHR_IN_ANGSTROM).to(data.pos.dtype)

    def probe_density(self, data, inv_states, equiv_states, probe_positions, probe_batch):
        '''predicted density of shape (num_probes,) from the backbone's per-layer states'''
        atom_batch = getattr(data, 'batch', None)
        if atom_batch is None:
            atom_batch = torch.zeros(data.pos.shape[0], dtype=torch.long, device=data.pos.device)
        probe_edges = pairs_within_cutoff(data.pos, atom_batch, probe_positions, probe_batch, self.cutoff, exclude_self=False)
        distance, diff = edge_vectors(data.pos, probe_positions, probe_edges) # (num_edges, 1), (num_edges, 3)
        num_probes = int(probe_positions.shape[0])
        for state in inv_states:
            assert state.shape == (data.pos.shape[0], self.probe_model.hidden_state_size)
        if self.variant == 'invariant':
            return self.probe_model(inv_states, probe_edges, distance, num_probes)
        return self.probe_model(inv_states, equiv_states, probe_edges, diff, distance, num_probes)

    def forward(self, data):
        inv_states, equiv_states = self.backbone.encode_layer_states(data)
        assert len(inv_states) == self.probe_model.num_interactions
        grid_index, probe_batch = self.sample_probes(data)
        positions = self.probe_positions(data, grid_index, probe_batch)
        density = self.probe_density(data, inv_states, equiv_states, positions, probe_batch)
        return {'grid_index': grid_index, 'probe_batch': probe_batch, 'density': density}

    def predict_points(self, data, points_angstrom, chunk: int = 20000):
        '''predicted density at given points of one molecule, the atom states computed once and the points in chunks'''
        num_graphs = int(data.density_matrix_dim.reshape(-1).shape[0])
        assert num_graphs == 1, 'predict_points takes one molecule'
        inv_states, equiv_states = self.backbone.encode_layer_states(data)
        out = []
        for start in range(0, int(points_angstrom.shape[0]), chunk):
            points = points_angstrom[start:start + chunk].to(data.pos.dtype)
            probe_batch = torch.zeros(points.shape[0], dtype=torch.long, device=points.device)
            out.append(self.probe_density(data, inv_states, equiv_states, points, probe_batch))
        return torch.cat(out)

    def target_density(self, data, grid_index, probe_batch):
        '''exact density at the probes of shape (num_probes,), electrons per cubic Angstrom, float64'''
        table = load_basis_table(self.basis_table, data.pos.device)
        target = torch.empty(grid_index.shape[0], dtype=torch.float64, device=grid_index.device)
        for graph in torch.unique(probe_batch).tolist():
            mask = probe_batch == graph
            origin, num_points = self.molecule_grid(data, graph)
            points_bohr = grid_points(origin, num_points, self.grid_spacing_bohr, grid_index[mask])
            target[mask] = true_density_at_points(data, graph, points_bohr, self.stored_target, table, self.point_chunk)
        return target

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
        '''mean squared error of the probe densities, as torch.nn.MSELoss in the reference'''
        if data is None:
            raise ValueError('the DeepDFT loss needs the batch to compute the target densities')
        with torch.no_grad():
            target = self.target_density(data, pred['grid_index'], pred['probe_batch']).to(pred['density'].dtype)
        error = pred['density'] - target
        mse = torch.mean(torch.square(error))
        mae = torch.mean(torch.abs(error.detach()))
        self.last_loss_components = {
            'supervised.probe_mse': {'raw': mse.detach(), 'weight': 1.0, 'weighted': mse.detach()},
            # reported only; the reference selects its checkpoint by the validation MAE
            'diagnostic.probe_mae': {'raw': mae, 'weight': 0.0, 'weighted': torch.zeros_like(mae)},
        }
        return mse, [mse]
