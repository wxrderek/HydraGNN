###########################################################################################
# DeepDFT probe models: probe vertices receive messages from the atom states of every interaction step
# References: Joergensen and Bhowmik, NeurIPS 2020 workshop (invariant, ProbeMessageModel) and
# npj Comput. Mater. 8, 183 (2022) (equivariant, PainnProbeMessageModel), references/deepdft/
# Source: references/deepdft/deepdft_code/densitymodel.py, MIT license, see
# hydragnn/models/backends/deepdft/LICENSE_DeepDFT.txt
# Ported by: Derek Wang
#
# The module and attribute names are those of the reference, so its state dict maps directly. The
# padding of the reference's batch dictionaries and the IRI, DORI and Hessian outputs are left out.
###########################################################################################

import math

import torch
from torch import nn

from hydragnn.models.backends.deepdft.layers import (
    MessageSum,
    PaiNNInteractionOneWay,
    PaiNNUpdate,
    ShiftedSoftplus,
    gaussian_expansion,
    sinc_expansion,
)


class InvariantProbeModel(nn.Module):
    '''probe part of the invariant DeepDFT model'''

    def __init__(self, num_interactions: int, hidden_state_size: int, cutoff: float, gaussian_expansion_step: float):
        super().__init__()

        self.num_interactions = num_interactions
        self.hidden_state_size = hidden_state_size
        self.cutoff = cutoff
        self.gaussian_expansion_step = gaussian_expansion_step

        edge_size = int(math.ceil(self.cutoff / self.gaussian_expansion_step))

        # Setup interaction networks
        self.messagesum_layers = nn.ModuleList(
            [MessageSum(hidden_state_size, edge_size, self.cutoff, include_receiver=True) for _ in range(num_interactions)]
        )

        # Setup transitions networks
        self.probe_state_gate_functions = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_state_size, hidden_state_size),
                    ShiftedSoftplus(),
                    nn.Linear(hidden_state_size, hidden_state_size),
                    nn.Sigmoid(),
                )
                for _ in range(num_interactions)
            ]
        )
        self.probe_state_transition_functions = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_state_size, hidden_state_size),
                    ShiftedSoftplus(),
                    nn.Linear(hidden_state_size, hidden_state_size),
                )
                for _ in range(num_interactions)
            ]
        )

        # Setup readout function
        self.readout_function = nn.Sequential(
            nn.Linear(hidden_state_size, hidden_state_size),
            ShiftedSoftplus(),
            nn.Linear(hidden_state_size, 1),
        )

    def forward(self, atom_representation, probe_edges, probe_edges_distance, num_probes: int):
        '''density at every probe of shape (num_probes,); probe_edges is (num_edges, 2) of (atom, probe)'''
        assert len(atom_representation) == self.num_interactions
        assert probe_edges.shape == (probe_edges_distance.shape[0], 2) and probe_edges_distance.shape[1] == 1

        # Expand edge features in Gaussian basis
        probe_edge_state = gaussian_expansion(probe_edges_distance, [(0.0, self.gaussian_expansion_step, self.cutoff)])

        # Apply interaction layers
        probe_state = torch.zeros(
            (num_probes, self.hidden_state_size),
            device=atom_representation[0].device,
            dtype=atom_representation[0].dtype,
        ) # (num_probes, hidden_state_size)
        for msg_layer, gate_layer, state_layer, nodes in zip(
            self.messagesum_layers,
            self.probe_state_gate_functions,
            self.probe_state_transition_functions,
            atom_representation,
        ):
            assert nodes.shape[1] == self.hidden_state_size
            msgsum = msg_layer(nodes, probe_edges, probe_edge_state, probe_edges_distance, probe_state)
            gates = gate_layer(probe_state)
            probe_state = probe_state * gates + (1 - gates) * state_layer(msgsum)

        return self.readout_function(probe_state).squeeze(1)


class EquivariantProbeModel(nn.Module):
    '''probe part of the equivariant DeepDFT model'''

    def __init__(self, num_interactions: int, hidden_state_size: int, cutoff: float, distance_embedding_size: int):
        super().__init__()

        self.num_interactions = num_interactions
        self.hidden_state_size = hidden_state_size
        self.cutoff = cutoff
        self.distance_embedding_size = distance_embedding_size

        # Setup interaction networks
        self.message_layers = nn.ModuleList(
            [
                PaiNNInteractionOneWay(hidden_state_size, self.distance_embedding_size, self.cutoff)
                for _ in range(num_interactions)
            ]
        )
        self.scalar_vector_update = nn.ModuleList([PaiNNUpdate(hidden_state_size) for _ in range(num_interactions)])

        # Setup readout function
        self.readout_function = nn.Sequential(
            nn.Linear(hidden_state_size, hidden_state_size),
            nn.SiLU(),
            nn.Linear(hidden_state_size, 1),
        )

    def forward(
        self,
        atom_representation_scalar,
        atom_representation_vector,
        probe_edges,
        probe_edges_diff,
        probe_edges_distance,
        num_probes: int,
    ):
        '''density at every probe of shape (num_probes,); probe_edges is (num_edges, 2) of (atom, probe)'''
        assert len(atom_representation_scalar) == self.num_interactions == len(atom_representation_vector)
        assert probe_edges.shape == (probe_edges_distance.shape[0], 2) and probe_edges_diff.shape == (probe_edges.shape[0], 3)

        # Expand edge features in sinc basis
        edge_state = sinc_expansion(probe_edges_distance, [(self.distance_embedding_size, self.cutoff)])

        # Apply interaction layers
        dtype = atom_representation_scalar[0].dtype
        device = atom_representation_scalar[0].device
        probe_state_scalar = torch.zeros((num_probes, self.hidden_state_size), device=device, dtype=dtype)
        probe_state_vector = torch.zeros((num_probes, 3, self.hidden_state_size), device=device, dtype=dtype)

        for msg_layer, update_layer, atom_nodes_scalar, atom_nodes_vector in zip(
            self.message_layers,
            self.scalar_vector_update,
            atom_representation_scalar,
            atom_representation_vector,
        ):
            assert atom_nodes_vector.shape == (atom_nodes_scalar.shape[0], 3, self.hidden_state_size)
            probe_state_scalar, probe_state_vector = msg_layer(
                atom_nodes_scalar,
                atom_nodes_vector,
                probe_state_scalar,
                probe_state_vector,
                edge_state,
                probe_edges_diff,
                probe_edges_distance,
                probe_edges,
            )
            probe_state_scalar, probe_state_vector = update_layer(probe_state_scalar, probe_state_vector)

        return self.readout_function(probe_state_scalar).squeeze(1)
