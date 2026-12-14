###########################################################################################
# DeepDFT layers, ported literally from the reference implementation
# References: Joergensen and Bhowmik, NeurIPS 2020 workshop (invariant model) and
# npj Comput. Mater. 8, 183 (2022) (equivariant model), references/deepdft/
# Source: references/deepdft/deepdft_code/layer.py, MIT license, see LICENSE_DeepDFT.txt in this folder
# Ported by: Derek Wang
#
# Changes from the source, all without effect on the numbers (check T1 of
# examples/deepdft_density/deepdft_density_test.py):
#   - the padded batch dictionaries of the reference are replaced by flat tensors with a molecule index
#   - edge vectors are computed for isolated molecules only, without unit cell displacements
#   - the constant tensors of cosine_cutoff and of the edge normalization are created on the input's device and dtype
# Edges follow the reference convention: an (num_edges, 2) tensor of (sender, receiver) indices.
###########################################################################################

import itertools
from typing import List, Tuple

import numpy as np
import torch
from torch import nn

# psi4's constant, used for every unit conversion of the DeepDFT code path
BOHR_IN_ANGSTROM = 0.52917721067
# length of ase.data.atomic_numbers, the size of the reference's atom embedding table (atomic numbers 0 to 118)
NUM_EMBEDDED_ELEMENTS = 119


def shifted_softplus(x):
    '''softplus of x minus the logarithm of 2'''
    return nn.functional.softplus(x) - np.log(2.0)


class ShiftedSoftplus(nn.Module):
    def forward(self, x):
        return shifted_softplus(x)


def pairs_within_cutoff(sender_positions, sender_batch, receiver_positions, receiver_batch, cutoff: float, exclude_self: bool):
    '''all (sender, receiver) pairs of the same molecule closer than the cutoff, as an (num_edges, 2) tensor'''
    # every pair of a molecule is enumerated and filtered by distance, so no pair within the cutoff is
    # dropped; torch_cluster radius searches cap the number of neighbours instead
    num_graphs = int(torch.max(torch.cat([sender_batch, receiver_batch]))) + 1
    sender_counts = torch.bincount(sender_batch, minlength=num_graphs) # (num_graphs,)
    receiver_counts = torch.bincount(receiver_batch, minlength=num_graphs) # (num_graphs,)
    sender_first = torch.cumsum(sender_counts, dim=0) - sender_counts # (num_graphs,)

    # each receiver is paired with every sender of its molecule
    partners = sender_counts[receiver_batch] # (num_receivers,)
    receivers = torch.repeat_interleave(torch.arange(receiver_batch.shape[0], device=receiver_batch.device), partners)
    block_start = torch.cumsum(partners, dim=0) - partners # (num_receivers,)
    position = torch.arange(int(partners.sum()), device=receiver_batch.device)
    position = position - torch.repeat_interleave(block_start, partners)
    senders = sender_first[receiver_batch[receivers]] + position

    keep = torch.linalg.norm(receiver_positions[receivers] - sender_positions[senders], dim=1) < cutoff
    if exclude_self:
        keep = keep & (senders != receivers)
    return torch.stack([senders[keep], receivers[keep]], dim=1)


def edge_vectors(sender_positions, receiver_positions, edges):
    '''distance of shape (num_edges, 1) and difference receiver minus sender of shape (num_edges, 3), as calc_distance'''
    diff = receiver_positions[edges[:, 1]] - sender_positions[edges[:, 0]] # num_edges, 3
    dist = torch.sqrt(torch.sum(torch.square(diff), dim=1, keepdim=True)) # num_edges, 1
    return dist, diff


def gaussian_expansion(input_x: torch.Tensor, expand_params: List[Tuple]):
    '''each feature in Gaussians of width step centred on start, start + step, ... below stop'''
    feat_list = torch.unbind(input_x, dim=1)
    expanded_list = []
    for step_tuple, feat in itertools.zip_longest(expand_params, feat_list):
        assert feat is not None, "Too many expansion parameters given"
        if step_tuple:
            start, step, stop = step_tuple
            feat_expanded = torch.unsqueeze(feat, dim=1)
            sigma = step
            basis_mu = torch.arange(
                start, stop, step, device=input_x.device, dtype=input_x.dtype
            )
            expanded_list.append(
                torch.exp(-((feat_expanded - basis_mu) ** 2) / (2.0 * sigma ** 2))
            )
        else:
            expanded_list.append(torch.unsqueeze(feat, 1))
    return torch.cat(expanded_list, dim=1)


def sinc_expansion(input_x: torch.Tensor, expand_params: List[Tuple]):
    '''each feature in n sinc functions sin(n pi f / cutoff) / f, as in DimeNet'''
    feat_list = torch.unbind(input_x, dim=1)
    expanded_list = []
    for step_tuple, feat in itertools.zip_longest(expand_params, feat_list):
        assert feat is not None, "Too many expansion parameters given"
        if step_tuple:
            n, cutoff = step_tuple
            feat_expanded = torch.unsqueeze(feat, dim=1)
            n_range = torch.arange(n, device=input_x.device, dtype=input_x.dtype) + 1
            # the reference multiplies by pi n / cutoff, as the original PaiNN does
            out = torch.sinc(n_range / cutoff * feat_expanded) * np.pi * n_range / cutoff
            expanded_list.append(out)
        else:
            expanded_list.append(torch.unsqueeze(feat, 1))
    return torch.cat(expanded_list, dim=1)


def cosine_cutoff(distance: torch.Tensor, cutoff: float):
    '''Behler-Parrinello cutoff, one half of cos(pi d / cutoff) plus one below the cutoff and zero beyond'''
    return torch.where(
        distance < cutoff,
        0.5 * (torch.cos(np.pi * distance / cutoff) + 1),
        torch.tensor(0.0, device=distance.device, dtype=distance.dtype),
    )


class SchnetMessageFunction(nn.Module):
    def __init__(self, input_size, edge_size, output_size, hard_cutoff):
        super().__init__()
        self.msg_function_edge = nn.Sequential(
            nn.Linear(edge_size, output_size),
            ShiftedSoftplus(),
            nn.Linear(output_size, output_size),
        )
        self.msg_function_node = nn.Sequential(
            nn.Linear(input_size, input_size),
            ShiftedSoftplus(),
            nn.Linear(input_size, output_size),
        )
        self.hard_cutoff = hard_cutoff

    def soft_cutoff_func(self, x):
        '''one minus the sigmoid of 5 times (distance minus (cutoff minus 1.5))'''
        return 1.0 - torch.sigmoid(5 * (x - (self.hard_cutoff - 1.5)))

    def forward(self, node_state, edge_state, edge_distance):
        gates = self.msg_function_edge(edge_state) * self.soft_cutoff_func(edge_distance)
        nodes = self.msg_function_node(node_state)
        return nodes * gates


class MessageSum(nn.Module):
    def __init__(self, node_size, edge_size, cutoff, include_receiver):
        super().__init__()

        self.include_receiver = include_receiver

        if include_receiver:
            input_size = node_size * 2
        else:
            input_size = node_size

        self.message_function = SchnetMessageFunction(input_size, edge_size, node_size, cutoff)

    def forward(self, node_state, edges, edge_state, edges_distance, receiver_nodes=None):
        '''sum of messages to each receiver; receiver_nodes replaces node_state as receivers if given'''
        # Compute all messages
        if self.include_receiver:
            if receiver_nodes is not None:
                senders = node_state[edges[:, 0]]
                receivers = receiver_nodes[edges[:, 1]]
                nodes = torch.cat((senders, receivers), dim=1)
            else:
                num_edges = edges.shape[0]
                nodes = torch.reshape(node_state[edges], (num_edges, -1))
        else:
            nodes = node_state[edges[:, 0]] # Only include sender in messages
        messages = self.message_function(nodes, edge_state, edges_distance)

        # Sum messages
        if receiver_nodes is not None:
            message_sum = torch.zeros_like(receiver_nodes)
        else:
            message_sum = torch.zeros_like(node_state)
        message_sum.index_add_(0, edges[:, 1], messages)

        return message_sum


class Interaction(nn.Module):
    def __init__(self, node_size, edge_size, cutoff, include_receiver=False):
        super().__init__()

        self.message_sum_module = MessageSum(node_size, edge_size, cutoff, include_receiver)

        self.state_transition_function = nn.Sequential(
            nn.Linear(node_size, node_size),
            ShiftedSoftplus(),
            nn.Linear(node_size, node_size),
        )

    def forward(self, node_state, edges, edge_state, edges_distance):
        # Compute sum of messages
        message_sum = self.message_sum_module(node_state, edges, edge_state, edges_distance)

        # State transition
        new_state = node_state + self.state_transition_function(message_sum)

        return new_state


class PaiNNUpdate(nn.Module):
    '''PaiNN style update network, the interaction between the scalar and the vector part'''

    def __init__(self, node_size):
        super().__init__()

        self.linearU = nn.Linear(node_size, node_size, bias=False)
        self.linearV = nn.Linear(node_size, node_size, bias=False)
        self.combined_mlp = nn.Sequential(
            nn.Linear(2 * node_size, node_size),
            nn.SiLU(),
            nn.Linear(node_size, 3 * node_size),
        )

    def forward(self, node_state_scalar, node_state_vector):
        Uv = self.linearU(node_state_vector) # num_nodes, 3, node_size
        Vv = self.linearV(node_state_vector) # num_nodes, 3, node_size

        Vv_norm = torch.linalg.norm(Vv, dim=1, keepdim=False) # num_nodes, node_size

        mlp_input = torch.cat((node_state_scalar, Vv_norm), dim=1) # num_nodes, node_size*2
        mlp_output = self.combined_mlp(mlp_input)

        a_ss, a_sv, a_vv = torch.split(mlp_output, node_state_scalar.shape[1], dim=1) # num_nodes, node_size

        inner_prod = torch.sum(Uv * Vv, dim=1) # num_nodes, node_size

        delta_v = torch.unsqueeze(a_vv, 1) * Uv # num_nodes, 3, node_size

        delta_s = a_ss + a_sv * inner_prod # num_nodes, node_size

        return node_state_scalar + delta_s, node_state_vector + delta_v


class PaiNNInteraction(nn.Module):
    '''PaiNN message step between atoms'''

    def __init__(self, node_size, edge_size, cutoff):
        super().__init__()

        self.filter_layer = nn.Linear(edge_size, 3 * node_size)

        self.cutoff = cutoff

        self.scalar_message_mlp = nn.Sequential(
            nn.Linear(node_size, node_size),
            nn.SiLU(),
            nn.Linear(node_size, 3 * node_size),
        )

    def forward(self, node_state_scalar, node_state_vector, edge_state, edge_vector, edge_distance, edges):
        # Compute all messages
        edge_vector_normalised = edge_vector / torch.maximum(
            torch.linalg.norm(edge_vector, dim=1, keepdim=True),
            torch.tensor(1e-12, device=edge_vector.device, dtype=edge_vector.dtype),
        ) # num_edges, 3

        filter_weight = self.filter_layer(edge_state) # num_edges, 3*node_size
        filter_weight = filter_weight * cosine_cutoff(edge_distance, self.cutoff)

        scalar_output = self.scalar_message_mlp(node_state_scalar) # num_nodes, 3*node_size
        scalar_output = scalar_output[edges[:, 0]] # num_edges, 3*node_size
        filter_output = filter_weight * scalar_output # num_edges, 3*node_size

        gate_state_vector, gate_edge_vector, gate_node_state = torch.split(
            filter_output, node_state_scalar.shape[1], dim=1
        )

        gate_state_vector = torch.unsqueeze(gate_state_vector, 1) # num_edges, 1, node_size
        gate_edge_vector = torch.unsqueeze(gate_edge_vector, 1) # num_edges, 1, node_size

        # Only include sender in messages
        messages_scalar = node_state_scalar[edges[:, 0]] * gate_node_state
        messages_state_vector = node_state_vector[edges[:, 0]] * gate_state_vector + gate_edge_vector * torch.unsqueeze(
            edge_vector_normalised, 2
        )

        # Sum messages
        message_sum_scalar = torch.zeros_like(node_state_scalar)
        message_sum_scalar.index_add_(0, edges[:, 1], messages_scalar)
        message_sum_vector = torch.zeros_like(node_state_vector)
        message_sum_vector.index_add_(0, edges[:, 1], messages_state_vector)

        # State transition
        new_state_scalar = node_state_scalar + message_sum_scalar
        new_state_vector = node_state_vector + message_sum_vector

        return new_state_scalar, new_state_vector


class PaiNNInteractionOneWay(nn.Module):
    '''PaiNN message step from atoms to probes, whose receivers are indexed apart from the senders'''

    def __init__(self, node_size, edge_size, cutoff):
        super().__init__()

        self.filter_layer = nn.Linear(edge_size, 3 * node_size)

        self.cutoff = cutoff

        self.scalar_message_mlp = nn.Sequential(
            nn.Linear(node_size, node_size),
            nn.SiLU(),
            nn.Linear(node_size, 3 * node_size),
        )

        # Ignore messages gate (not part of original PaiNN network)
        self.update_gate_mlp = nn.Sequential(
            nn.Linear(node_size, 2 * node_size),
            nn.SiLU(),
            nn.Linear(2 * node_size, 2 * node_size),
            nn.Sigmoid(),
        )

    def forward(
        self,
        sender_node_state_scalar,
        sender_node_state_vector,
        receiver_node_state_scalar,
        receiver_node_state_vector,
        edge_state,
        edge_vector,
        edge_distance,
        edges,
    ):
        # Compute all messages
        edge_vector_normalised = edge_vector / torch.maximum(
            torch.linalg.norm(edge_vector, dim=1, keepdim=True),
            torch.tensor(1e-12, device=edge_vector.device, dtype=edge_vector.dtype),
        ) # num_edges, 3

        filter_weight = self.filter_layer(edge_state) # num_edges, 3*node_size
        filter_weight = filter_weight * cosine_cutoff(edge_distance, self.cutoff)

        scalar_output = self.scalar_message_mlp(sender_node_state_scalar) # num_nodes, 3*node_size
        scalar_output = scalar_output[edges[:, 0]] # num_edges, 3*node_size
        filter_output = filter_weight * scalar_output # num_edges, 3*node_size

        gate_state_vector, gate_edge_vector, gate_node_state = torch.split(
            filter_output, sender_node_state_scalar.shape[1], dim=1
        )

        gate_state_vector = torch.unsqueeze(gate_state_vector, 1) # num_edges, 1, node_size
        gate_edge_vector = torch.unsqueeze(gate_edge_vector, 1) # num_edges, 1, node_size

        # Only include sender in messages
        messages_scalar = sender_node_state_scalar[edges[:, 0]] * gate_node_state
        messages_state_vector = sender_node_state_vector[edges[:, 0]] * gate_state_vector + gate_edge_vector * torch.unsqueeze(
            edge_vector_normalised, 2
        )

        # Sum messages
        message_sum_scalar = torch.zeros_like(receiver_node_state_scalar)
        message_sum_scalar.index_add_(0, edges[:, 1], messages_scalar)
        message_sum_vector = torch.zeros_like(receiver_node_state_vector)
        message_sum_vector.index_add_(0, edges[:, 1], messages_state_vector)

        # State transition
        update_gate_scalar, update_gate_vector = torch.split(
            self.update_gate_mlp(message_sum_scalar),
            receiver_node_state_scalar.shape[1],
            dim=1,
        )
        update_gate_vector = torch.unsqueeze(update_gate_vector, 1) # num_nodes, 1, node_size
        new_state_scalar = update_gate_scalar * receiver_node_state_scalar + (1.0 - update_gate_scalar) * message_sum_scalar
        new_state_vector = update_gate_vector * receiver_node_state_vector + (1.0 - update_gate_vector) * message_sum_vector

        return new_state_scalar, new_state_vector
