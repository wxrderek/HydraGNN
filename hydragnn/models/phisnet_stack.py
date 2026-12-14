###########################################################################################
# PhiSNet atomic representation network as a HydraGNN backbone
# Reference: Unke et al., NeurIPS 2021 (references/phisnet/), Section 3.2, Equations 14 and 15
# Source: nablaDFT PhiSNet, nn/neural_network.py, MIT license, see hydragnn/models/backends/phisnet/LICENSE_nablaDFT.txt
# Ported by: Derek Wang
###########################################################################################

import logging

import torch
from torch import nn

from .base import Base
from hydragnn.models.backends.phisnet.layers import (
    BOHR_IN_ANGSTROM,
    MAX_SUPPORTED_DEGREE,
    ClebschGordan,
    ExponentialBernsteinRadialBasisFunctions,
    ModularBlock,
    SphericalEmbedding,
    intra_molecule_pairs,
    pack_degrees,
    spherical_harmonics,
    unpack_degrees,
)

# the electron configuration table of the embedding covers atomic numbers up to 86
MAX_ATOMIC_NUMBER = 86


class PhiSNetStack(Base):
    '''PhiSNet embedding and modular blocks; the degree-0 atomic features are HydraGNN's node features'''

    # with a consumer of the scalar features only (energy head, dense head, Schur decoder) some parameters get no gradient
    requires_find_unused_parameters = True

    def __init__(
        self,
        input_args,
        conv_args,
        edge_dim,
        num_radial: int,
        radius: float,
        max_ell: int,
        phisnet_graph: str,
        phisnet_rbf_initial_gamma,
        phisnet_num_residual_pre_x: int,
        phisnet_num_residual_post_x: int,
        phisnet_num_residual_pre_vi: int,
        phisnet_num_residual_pre_vj: int,
        phisnet_num_residual_post_v: int,
        phisnet_num_residual_output: int,
        periodic_boundary_conditions: bool,
        *args,
        **kwargs,
    ):
        if edge_dim is not None and edge_dim > 0:
            raise ValueError('PhiSNet does not use edge features; remove edge_features from the config')
        if periodic_boundary_conditions:
            raise ValueError('PhiSNet is implemented for molecules only, not for periodic boundary conditions')
        if phisnet_graph not in ('within_cutoff', 'stored', 'stored_reversed'):
            raise ValueError(f"phisnet_graph must be 'within_cutoff', 'stored' or 'stored_reversed', got {phisnet_graph}")
        if num_radial is None or radius is None or max_ell is None:
            raise ValueError('PhiSNet requires num_radial, radius and max_ell in the Architecture config')
        if not 0 <= int(max_ell) <= MAX_SUPPORTED_DEGREE:
            raise ValueError(f'PhiSNet max_ell must be between 0 and {MAX_SUPPORTED_DEGREE}, got {max_ell}')

        # plain attributes only, since Base.__init__ builds the modules through _init_conv
        self.edge_dim = None
        self.is_edge_model = True
        self.num_radial = int(num_radial)
        self.radius = float(radius)
        self.max_ell = int(max_ell)
        self.phisnet_graph = phisnet_graph
        # the paper's initial inverse length scale is 0.5 per bohr, converted to per Angstrom
        if phisnet_rbf_initial_gamma is None:
            phisnet_rbf_initial_gamma = 0.5 / BOHR_IN_ANGSTROM
        self.phisnet_rbf_initial_gamma = float(phisnet_rbf_initial_gamma)
        self.num_residual = {
            'pre_x': int(phisnet_num_residual_pre_x),
            'post_x': int(phisnet_num_residual_post_x),
            'pre_vi': int(phisnet_num_residual_pre_vi),
            'pre_vj': int(phisnet_num_residual_pre_vj),
            'post_v': int(phisnet_num_residual_post_v),
            'output': int(phisnet_num_residual_output),
        }
        # the encoder output is final, so Base applies no batch norm or activation after each block
        self.skip_post_conv_processing = True
        super().__init__(input_args, conv_args, *args, **kwargs)

        if self.use_global_attn:
            raise ValueError('PhiSNet does not support global attention')
        if self.use_graph_attr_conditioning:
            raise ValueError(
                'PhiSNet does not support graph attribute conditioning: it would act on a copy of the '
                'scalar features that does not feed back into the next block'
            )

        logging.info(
            'PhiSNet backbone: %d features, maximum degree %d, %d blocks, %d radial functions, cutoff %.6f '
            'Angstrom (%.6f bohr), initial inverse length scale %.6f per Angstrom (%.6f per bohr), graph %s',
            self.hidden_dim, self.max_ell, self.num_conv_layers, self.num_radial, self.radius,
            self.radius / BOHR_IN_ANGSTROM, self.phisnet_rbf_initial_gamma,
            self.phisnet_rbf_initial_gamma * BOHR_IN_ANGSTROM, self.phisnet_graph,
        )
        if self.phisnet_graph == 'within_cutoff':
            logging.info(
                'PhiSNet backbone: messages pass between all atom pairs of a molecule closer than the cutoff; '
                'the stored edge_index is not used'
            )

    def _init_conv(self):
        # one Clebsch-Gordan module is shared by every layer, as in the reference; degrees reach the
        # feature degree in the backbone and 4 in the output of the matrix head
        self.clebsch_gordan = ClebschGordan(max(self.max_ell, 4))
        self.embedding = SphericalEmbedding(self.max_ell, self.hidden_dim, MAX_ATOMIC_NUMBER + 1)
        # one inverse length scale for every radial expansion of the network, supplement S2.2
        self.radial_basis_functions = ExponentialBernsteinRadialBasisFunctions(
            self.num_radial, self.radius, self.phisnet_rbf_initial_gamma
        )
        for _ in range(self.num_conv_layers):
            self.graph_convs.append(
                PhiSNetConv(
                    ModularBlock(
                        self.max_ell,
                        self.hidden_dim,
                        self.num_radial,
                        self.num_residual['pre_x'],
                        self.num_residual['post_x'],
                        self.num_residual['pre_vi'],
                        self.num_residual['pre_vj'],
                        self.num_residual['post_v'],
                        self.num_residual['output'],
                        self.clebsch_gordan,
                        True,
                    ),
                    self.max_ell,
                    self.hidden_dim,
                )
            )
            self.feature_layers.append(nn.Identity())

    def get_conv(self, input_dim, output_dim, last_layer=False, edge_dim=None):
        # Base calls this only to build conv-type node heads
        raise ValueError("PhiSNet supports node heads of type 'mlp' only, not 'conv'")

    def atomic_numbers(self, data):
        '''integer atomic numbers of shape (num_atoms,), from data.atomic_numbers or else the first column of data.x'''
        values = data.atomic_numbers if getattr(data, 'atomic_numbers', None) is not None else data.x[:, 0]
        values = values.reshape(-1)
        rounded = values.round()
        assert torch.equal(values, rounded), 'PhiSNet needs integer atomic numbers'
        Z = rounded.to(torch.int64)
        assert int(Z.min()) >= 1 and int(Z.max()) <= MAX_ATOMIC_NUMBER, (
            f'PhiSNet supports atomic numbers 1 to {MAX_ATOMIC_NUMBER}, got {int(Z.min())} to {int(Z.max())}'
        )
        return Z

    def edges(self, data):
        '''message-passing edges as a PyG edge_index of shape (2, E), row 0 the sending atom, row 1 the receiving atom'''
        if self.phisnet_graph == 'stored':
            shifts = getattr(data, 'edge_shifts', None)
            assert shifts is None or not bool(torch.any(shifts != 0)), 'PhiSNet does not support periodic edges'
            return data.edge_index.to(torch.long)
        if self.phisnet_graph == 'stored_reversed':
            # the stored edges with row 0 as the receiving atom, the direction PAINNStack uses; on a capped,
            # asymmetric graph this gives exactly the messages of the PaiNN runs
            shifts = getattr(data, 'edge_shifts', None)
            assert shifts is None or not bool(torch.any(shifts != 0)), 'PhiSNet does not support periodic edges'
            return data.edge_index.to(torch.long).flip(0)

        # all ordered pairs closer than the cutoff; the radial functions are exactly zero from the
        # cutoff on, so dropping the other pairs changes no sum
        receiver, sender = intra_molecule_pairs(self.batch_vector(data))
        distances = torch.linalg.norm(data.pos[sender] - data.pos[receiver], dim=-1) # (P,)
        keep = distances < self.radius
        return torch.stack([sender[keep], receiver[keep]], dim=0)

    @staticmethod
    def batch_vector(data):
        '''molecule index of every atom, all zero for a single unbatched molecule'''
        batch = getattr(data, 'batch', None)
        if batch is None:
            return torch.zeros(data.pos.shape[0], dtype=torch.long, device=data.pos.device)
        return batch.to(torch.long)

    def edge_geometry(self, pos, edge_index):
        '''radial functions of shape (E, 1, K) and packed spherical harmonics of shape (E, (L + 1) squared, 1)'''
        # displacement from the receiving atom i to the sending atom j, as rij = Rj - Ri in the reference
        displacement = pos[edge_index[0]] - pos[edge_index[1]] # (E, 3)
        distance = torch.linalg.norm(displacement, dim=-1, keepdim=True) # (E, 1)
        rbf = self.radial_basis_functions(distance).unsqueeze(1) # (E, 1, K)
        sph = spherical_harmonics(self.max_ell, displacement / distance)
        return rbf, pack_degrees([Y.unsqueeze(-1) for Y in sph])

    def _embedding(self, data):
        assert data.pos is not None, 'PhiSNet requires node positions (data.pos)'
        Z = self.atomic_numbers(data)
        edge_index = self.edges(data)
        edge_rbf, edge_sph = self.edge_geometry(data.pos, edge_index)

        xs = self.embedding(Z)
        x = pack_degrees(xs) # (num_atoms, (L + 1) squared, F)
        # the state carries the next block's input and the running sum of block outputs
        state = torch.stack([x, torch.zeros_like(x)], dim=1) # (num_atoms, 2, (L + 1) squared, F)
        conv_args = {'edge_index': edge_index, 'edge_rbf': edge_rbf, 'edge_sph': edge_sph}
        return x[:, 0, :], state, conv_args

    def __str__(self):
        return 'PhiSNetStack'


class PhiSNetConv(nn.Module):
    '''one modular block acting on the packed state, adding its output to the running sum of outputs'''

    def __init__(self, block, max_ell: int, num_features: int):
        super().__init__()
        self.block = block
        self.max_ell = max_ell
        self.num_features = num_features

    def forward(self, inv_node_feat, equiv_node_feat, edge_index, edge_rbf, edge_sph):
        # inv_node_feat is not read: it is the degree-0 part of the running sum, already in the state
        num_atoms = equiv_node_feat.shape[0]
        width = (self.max_ell + 1) ** 2
        assert equiv_node_feat.shape == (num_atoms, 2, width, self.num_features)
        assert edge_rbf.shape[0] == edge_index.shape[1] and edge_sph.shape == (edge_index.shape[1], width, 1)

        xs = unpack_degrees(equiv_node_feat[:, 0], self.max_ell)
        fs = unpack_degrees(equiv_node_feat[:, 1], self.max_ell)
        sph = unpack_degrees(edge_sph, self.max_ell)
        xs, ys = self.block(xs, edge_rbf, sph, edge_index[1], edge_index[0])
        fs = [f + y for f, y in zip(fs, ys)]

        f = pack_degrees(fs)
        state = torch.stack([pack_degrees(xs), f], dim=1)
        return f[:, 0, :], state
