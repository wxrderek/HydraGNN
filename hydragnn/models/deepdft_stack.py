###########################################################################################
# DeepDFT atom models as HydraGNN backbones
# References: Joergensen and Bhowmik, NeurIPS 2020 workshop (invariant model, AtomRepresentationModel)
# and npj Comput. Mater. 8, 183 (2022) (equivariant model, PainnAtomRepresentationModel), references/deepdft/
# Source: references/deepdft/deepdft_code/densitymodel.py, MIT license, see
# hydragnn/models/backends/deepdft/LICENSE_DeepDFT.txt
# Ported by: Derek Wang
#
# One conv is one interaction step of the reference. The node states after every step are what the
# DeepDFT probe decoder (hydragnn/decoders/deepdft/) reads, through Base.encode_layer_states.
###########################################################################################

import logging
import math

import torch
from torch import nn

from .base import Base
from hydragnn.models.backends.deepdft.layers import (
    NUM_EMBEDDED_ELEMENTS,
    Interaction,
    PaiNNInteraction,
    PaiNNUpdate,
    edge_vectors,
    gaussian_expansion,
    pairs_within_cutoff,
    sinc_expansion,
)


class DeepDFTStackMixin:
    '''graph, atomic numbers and refusals shared by the two DeepDFT atom models'''

    def check_supported(self):
        '''refuse the HydraGNN options the reference does not have'''
        if self.use_global_attn:
            raise ValueError(f'{self} does not support global attention')
        if self.use_graph_attr_conditioning:
            raise ValueError(f'{self} does not support graph attribute conditioning')

    def atomic_numbers(self, data):
        '''integer atomic numbers of shape (num_atoms,), from data.atomic_numbers or else the first column of data.x'''
        values = data.atomic_numbers if getattr(data, 'atomic_numbers', None) is not None else data.x[:, 0]
        values = values.reshape(-1)
        rounded = values.round()
        assert torch.equal(values, rounded), f'{self} needs integer atomic numbers'
        Z = rounded.to(torch.int64)
        assert int(Z.min()) >= 1 and int(Z.max()) < NUM_EMBEDDED_ELEMENTS, (
            f'{self} embeds atomic numbers 1 to {NUM_EMBEDDED_ELEMENTS - 1}, got {int(Z.min())} to {int(Z.max())}'
        )
        return Z

    @staticmethod
    def batch_vector(data):
        '''molecule index of every atom, all zero for a single unbatched molecule'''
        batch = getattr(data, 'batch', None)
        if batch is None:
            return torch.zeros(data.pos.shape[0], dtype=torch.long, device=data.pos.device)
        return batch.to(torch.long)

    def edges(self, data):
        '''atom edges as an (num_edges, 2) tensor of (sender, receiver), the convention of the reference'''
        if self.deepdft_graph == 'stored':
            shifts = getattr(data, 'edge_shifts', None)
            assert shifts is None or not bool(torch.any(shifts != 0)), f'{self} does not support periodic edges'
            # PyG edge_index has the source in row 0 and the target in row 1
            return data.edge_index.to(torch.long).t()
        batch = self.batch_vector(data)
        return pairs_within_cutoff(data.pos, batch, data.pos, batch, self.radius, exclude_self=True)

    def get_conv(self, input_dim, output_dim, last_layer=False, edge_dim=None):
        # Base calls this only to build conv-type node heads
        raise ValueError(f"{self} supports node heads of type 'mlp' only, not 'conv'")


def check_init_arguments(name: str, edge_dim, radius, deepdft_graph: str, periodic_boundary_conditions: bool):
    '''refusals that need no constructed module'''
    if edge_dim is not None and edge_dim > 0:
        raise ValueError(f'{name} does not use edge features; remove edge_features from the config')
    if periodic_boundary_conditions:
        raise ValueError(f'{name} is implemented for isolated molecules only, not for periodic boundary conditions')
    if deepdft_graph not in ('within_cutoff', 'stored'):
        raise ValueError(f"deepdft_graph must be 'within_cutoff' or 'stored', got {deepdft_graph}")
    if radius is None:
        raise ValueError(f'{name} requires radius, the cutoff in Angstrom, in the Architecture config')


class DeepDFTSchNetStack(DeepDFTStackMixin, Base):
    '''the invariant DeepDFT atom model (AtomRepresentationModel of the reference)'''

    def __init__(
        self,
        input_args,
        conv_args,
        edge_dim,
        radius: float,
        deepdft_gaussian_step: float,
        deepdft_graph: str,
        periodic_boundary_conditions: bool,
        *args,
        **kwargs,
    ):
        check_init_arguments('DeepDFTSchNet', edge_dim, radius, deepdft_graph, periodic_boundary_conditions)
        # plain attributes only, since Base.__init__ builds the modules through _init_conv
        self.edge_dim = None
        self.is_edge_model = True
        self.radius = float(radius)
        self.gaussian_expansion_step = float(deepdft_gaussian_step)
        self.deepdft_graph = deepdft_graph
        # number of Gaussians of the edge expansion, as in the reference
        self.edge_size = int(math.ceil(self.radius / self.gaussian_expansion_step))
        # the reference applies nothing between interaction steps
        self.skip_post_conv_processing = True
        super().__init__(input_args, conv_args, *args, **kwargs)
        self.check_supported()
        logging.info(
            'DeepDFTSchNet backbone: %d features, %d interactions, cutoff %.6f Angstrom, %d Gaussians of step %.6f '
            'Angstrom, graph %s', self.hidden_dim, self.num_conv_layers, self.radius, self.edge_size,
            self.gaussian_expansion_step, self.deepdft_graph,
        )
        if self.deepdft_graph == 'within_cutoff':
            logging.info('DeepDFTSchNet backbone: all atom pairs closer than the cutoff, the stored edge_index is not used')

    def _init_conv(self):
        self.atom_embeddings = nn.Embedding(NUM_EMBEDDED_ELEMENTS, self.hidden_dim)
        for _ in range(self.num_conv_layers):
            self.graph_convs.append(
                DeepDFTSchNetConv(
                    Interaction(self.hidden_dim, self.edge_size, self.radius, include_receiver=True)
                )
            )
            self.feature_layers.append(nn.Identity())

    def _embedding(self, data):
        assert data.pos is not None, 'DeepDFTSchNet requires node positions (data.pos)'
        nodes = self.atom_embeddings(self.atomic_numbers(data)) # (num_atoms, hidden_dim)
        edges = self.edges(data) # (num_edges, 2)
        edges_distance, _ = edge_vectors(data.pos, data.pos, edges) # (num_edges, 1)
        edge_state = gaussian_expansion(edges_distance, [(0.0, self.gaussian_expansion_step, self.radius)])
        assert edge_state.shape == (edges.shape[0], self.edge_size)
        conv_args = {'edges': edges, 'edge_state': edge_state, 'edges_distance': edges_distance}
        # no equivariant features; the positions are passed on unchanged
        return nodes, data.pos, conv_args

    def __str__(self):
        return 'DeepDFTSchNetStack'


class DeepDFTSchNetConv(nn.Module):
    '''one interaction step of the invariant atom model'''

    def __init__(self, interaction):
        super().__init__()
        self.interaction = interaction

    def forward(self, inv_node_feat, equiv_node_feat, edges, edge_state, edges_distance):
        new_state = self.interaction(inv_node_feat, edges, edge_state, edges_distance)
        assert new_state.shape == inv_node_feat.shape
        return new_state, equiv_node_feat


class DeepDFTPaiNNStack(DeepDFTStackMixin, Base):
    '''the equivariant DeepDFT atom model (PainnAtomRepresentationModel of the reference)'''

    def __init__(
        self,
        input_args,
        conv_args,
        edge_dim,
        num_radial: int,
        radius: float,
        deepdft_graph: str,
        periodic_boundary_conditions: bool,
        *args,
        **kwargs,
    ):
        check_init_arguments('DeepDFTPaiNN', edge_dim, radius, deepdft_graph, periodic_boundary_conditions)
        if num_radial is None:
            raise ValueError('DeepDFTPaiNN requires num_radial, the number of sinc functions, in the Architecture config')
        self.edge_dim = None
        self.is_edge_model = True
        self.radius = float(radius)
        self.distance_embedding_size = int(num_radial)
        self.deepdft_graph = deepdft_graph
        self.skip_post_conv_processing = True
        super().__init__(input_args, conv_args, *args, **kwargs)
        self.check_supported()
        logging.info(
            'DeepDFTPaiNN backbone: %d features, %d interactions, cutoff %.6f Angstrom, %d sinc functions, graph %s',
            self.hidden_dim, self.num_conv_layers, self.radius, self.distance_embedding_size, self.deepdft_graph,
        )
        if self.deepdft_graph == 'within_cutoff':
            logging.info('DeepDFTPaiNN backbone: all atom pairs closer than the cutoff, the stored edge_index is not used')

    def _init_conv(self):
        self.atom_embeddings = nn.Embedding(NUM_EMBEDDED_ELEMENTS, self.hidden_dim)
        for _ in range(self.num_conv_layers):
            self.graph_convs.append(
                DeepDFTPaiNNConv(
                    PaiNNInteraction(self.hidden_dim, self.distance_embedding_size, self.radius),
                    PaiNNUpdate(self.hidden_dim),
                )
            )
            self.feature_layers.append(nn.Identity())

    def _embedding(self, data):
        assert data.pos is not None, 'DeepDFTPaiNN requires node positions (data.pos)'
        nodes_scalar = self.atom_embeddings(self.atomic_numbers(data)) # (num_atoms, hidden_dim)
        nodes_vector = torch.zeros(
            (nodes_scalar.shape[0], 3, self.hidden_dim), dtype=nodes_scalar.dtype, device=nodes_scalar.device
        ) # (num_atoms, 3, hidden_dim)
        edges = self.edges(data) # (num_edges, 2)
        edges_distance, edges_diff = edge_vectors(data.pos, data.pos, edges) # (num_edges, 1), (num_edges, 3)
        edge_state = sinc_expansion(edges_distance, [(self.distance_embedding_size, self.radius)])
        assert edge_state.shape == (edges.shape[0], self.distance_embedding_size)
        conv_args = {'edges': edges, 'edge_state': edge_state, 'edges_diff': edges_diff, 'edges_distance': edges_distance}
        return nodes_scalar, nodes_vector, conv_args

    def __str__(self):
        return 'DeepDFTPaiNNStack'


class DeepDFTPaiNNConv(nn.Module):
    '''one interaction step of the equivariant atom model, the message step followed by the update'''

    def __init__(self, interaction, update):
        super().__init__()
        self.interaction = interaction
        self.update = update

    def forward(self, inv_node_feat, equiv_node_feat, edges, edge_state, edges_diff, edges_distance):
        num_atoms, hidden_dim = inv_node_feat.shape
        assert equiv_node_feat.shape == (num_atoms, 3, hidden_dim)
        nodes_scalar, nodes_vector = self.interaction(
            inv_node_feat, equiv_node_feat, edge_state, edges_diff, edges_distance, edges
        )
        nodes_scalar, nodes_vector = self.update(nodes_scalar, nodes_vector)
        return nodes_scalar, nodes_vector
