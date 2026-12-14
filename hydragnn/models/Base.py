##############################################################################
# Copyright (c) 2026, Oak Ridge National Laboratory                          #
# All rights reserved.                                                       #
#                                                                            #
# This file is part of HydraGNN and is distributed under a BSD 3-clause      #
# license. For the licensing terms see the LICENSE file in the top-level     #
# directory.                                                                 #
#                                                                            #
# SPDX-License-Identifier: BSD-3-Clause                                      #
##############################################################################

import logging

import torch
from torch.nn import Embedding, ModuleList, Sequential, ReLU, Linear, Module, ModuleDict, Identity
import torch.nn.functional as F
from torch_geometric.nn import (
    BatchNorm,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from torch_geometric.nn import Sequential as PyGSequential
from torch_geometric.utils import to_dense_batch
from torch.utils.checkpoint import checkpoint
import torch_scatter
from hydragnn.utils.model import activation_function_selection, loss_function_selection
from hydragnn.utils.pooling import build_graph_pooling
import sys
import pdb
from hydragnn.utils.distributed import get_device
from hydragnn.utils.print.print_utils import print_master
from hydragnn.utils.model.operations import get_edge_vectors_and_lengths
from hydragnn.globalAtt.gps import HydraGPSConv
from hydragnn.globalAtt.equivariant_local_global import EquivariantLocalGlobalConv
from hydragnn.loss_reporting import supervised_loss_report
import hydragnn.utils.profiling_and_tracing.tracer as tr

import inspect


class Base(Module):
    # the training loop passes the batch to loss() as data= only for models that declare this
    loss_accepts_data = True

    def __init__(
        self,
        input_args: str,
        conv_args: str,
        input_dim: int,
        hidden_dim: int,
        output_dim: list,
        pe_dim: int,
        global_attn_engine: str,
        global_attn_type: str,
        global_attn_heads: int,
        output_type: list,
        config_heads: dict,
        activation_function_type: str,
        loss_function_type: str,
        equivariance: bool,
        ilossweights_hyperp: int = 1,  # if =1, considering weighted losses for different tasks and treat the weights as hyper parameters
        loss_weights: list = [1.0, 1.0, 1.0],  # weights for losses of different tasks
        ilossweights_nll: int = 0,  # if =1, using the scalar uncertainty as weights, as in paper# https://openaccess.thecvf.com/content_cvpr_2018/papers/Kendall_Multi-Task_Learning_Using_CVPR_2018_paper.pdf
        freeze_conv=False,
        initial_bias=None,
        dropout: float = 0.25,
        num_conv_layers: int = 16,
        num_nodes: int = None,
        graph_pooling: str = "mean",
        max_nodes: int = None,
        use_graph_attr_conditioning: bool = False,
        graph_attr_conditioning_mode: str = "concat_node",
        equivariant_attn_lmax: int = 1,
        equivariant_attn_num_radial: int = 16,
        equivariant_attn_feedforward_multiplier: int = 2,
        equivariant_attn_allow_scalar_only: bool = False,
        equivariant_attn_require_tensor_coupling: bool = True,
        equivariant_attn_chunk_size: int | None = 512,
        equivariant_attn_coupling_mode: str = "parallel",
        equivariant_attn_periodic: bool = False,
        equivariant_attn_periodic_replication: int | list[int] = 1,
        attn_only: bool = False,
        *,
        equivariant_attn_num_hidden_layers: int = 1,
    ):
        super().__init__()
        self.device = get_device()
        self.input_args = input_args
        self.conv_args = conv_args
        self.global_attn_engine = global_attn_engine
        self.global_attn_type = global_attn_type
        self.attn_only = bool(attn_only)
        self.input_dim = input_dim
        self.pe_dim = pe_dim
        self.global_attn_heads = global_attn_heads
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.global_attn_dropout = dropout
        self.equivariant_attn_lmax = equivariant_attn_lmax
        self.equivariant_attn_num_radial = equivariant_attn_num_radial
        self.equivariant_attn_num_hidden_layers = equivariant_attn_num_hidden_layers
        self.equivariant_attn_feedforward_multiplier = (
            equivariant_attn_feedforward_multiplier
        )
        self.equivariant_attn_allow_scalar_only = equivariant_attn_allow_scalar_only
        self.equivariant_attn_require_tensor_coupling = (
            equivariant_attn_require_tensor_coupling
        )
        self.equivariant_attn_chunk_size = equivariant_attn_chunk_size
        self.equivariant_attn_coupling_mode = equivariant_attn_coupling_mode
        self.equivariant_attn_periodic = equivariant_attn_periodic
        self.equivariant_attn_periodic_replication = (
            equivariant_attn_periodic_replication
        )
        self.num_conv_layers = num_conv_layers
        self.graph_convs = ModuleList()
        self.feature_layers = ModuleList()
        self.num_nodes = num_nodes
        self.max_nodes = max_nodes # max nodes of any graph in the dataset
        ##One head represent one variable
        ##Head can have different sizes, head_dims
        self.heads_NN = ModuleList()
        self.config_heads = config_heads
        self.head_type = output_type
        self.head_dims = output_dim
        self.num_heads = len(self.head_dims)
        ##convolutional layers for node level predictions
        self.convs_node_hidden = ModuleDict({})
        self.batch_norms_node_hidden = ModuleDict({})
        self.convs_node_output = ModuleDict({})
        self.batch_norms_node_output = ModuleDict({})
        self.equivariance = equivariance
        self.activation_function = activation_function_selection(
            activation_function_type
        )
        self.use_graph_attr_conditioning = use_graph_attr_conditioning
        self.graph_attr_conditioning_mode = graph_attr_conditioning_mode.lower()
        if self.graph_attr_conditioning_mode not in (
            "film",
            "concat_node",
            "fuse_pool",
        ):
            raise ValueError(
                "graph_attr_conditioning_mode must be one of: 'film', 'concat_node', 'fuse_pool'."
            )

        # output variance for Gaussian negative log likelihood loss
        self.var_output = 0
        if loss_function_type == "GaussianNLLLoss":
            self.var_output = 1
        self.loss_function_type = loss_function_type

        self.loss_function = loss_function_selection(loss_function_type)
        self.ilossweights_nll = ilossweights_nll
        self.ilossweights_hyperp = ilossweights_hyperp
        if self.ilossweights_hyperp * self.ilossweights_nll == 1:
            raise ValueError(
                "ilossweights_hyperp and ilossweights_nll cannot be both set to 1."
            )
        if self.ilossweights_hyperp == 1:
            if len(loss_weights) != self.num_heads:
                raise ValueError(
                    "Inconsistent number of loss weights and tasks: "
                    + str(len(loss_weights))
                    + " VS "
                    + str(self.num_heads)
                )
            else:
                self.loss_weights = loss_weights
            weightabssum = sum(abs(number) for number in self.loss_weights)
            self.loss_weights = [iw / weightabssum for iw in self.loss_weights]

        # Condition to pass edge_attr through forward propagation.
        self.use_edge_attr = False
        if (
            hasattr(self, "edge_dim")
            and self.edge_dim is not None
            and self.edge_dim > 0
        ):
            self.use_edge_attr = True
            if "edge_attr" not in self.input_args:
                self.input_args += ", edge_attr"
            if "edge_attr" not in self.conv_args:
                self.conv_args += ", edge_attr"

        # Graph pooling policy. graph_pooling accepts either a bare string or a dict of form
        # {"type": ..., "pool_config": {...}}. 
        if isinstance(graph_pooling, dict):
            pool_mode = graph_pooling.get("type", "mean").lower()
            pool_config = dict(graph_pooling.get("pool_config", {}))
        else:
            pool_mode = graph_pooling.lower()
            pool_config = {}
        if pool_mode == "sum":
            pool_mode = "add"

        # max_nodes may arrive as a constructor arg for PAINN/EGNN or inside the pooling sub-dict
        if self.max_nodes is None and pool_config.get("max_nodes", None) is not None:
            self.max_nodes = int(pool_config["max_nodes"])
        pool_config.pop("max_nodes", None)  # passed separately, not as a pooler kwarg

        legacy_reductions = {
            "mean": (global_mean_pool, "mean"),
            "add": (global_add_pool, "sum"),
            "max": (global_max_pool, "max"),
        }
        self.graph_pooling = pool_mode

        if pool_mode in legacy_reductions:
            # legacy global reduction have no submodule pooler
            self.graph_pool = None
            self.graph_pool_fn, self.graph_pool_reduction = legacy_reductions[pool_mode]
            self.pooled_shape = (1, hidden_dim)
            self.pooled_dim = hidden_dim # pooled_dim forced to hidden_dim by architecture
        else:
            # new hierarchical poolers
            self.graph_pool = build_graph_pooling(
                pool_mode, hidden_dim, self.max_nodes, **pool_config
            )
            self.graph_pool_fn = None
            self.graph_pool_reduction = None
            self.pooled_shape = self.graph_pool.pooled_shape
            self.pooled_dim = self.graph_pool.pooled_dim

        self.input_feature_encoders = ModuleDict()
        self.input_feature_encoding_config = []
        self.atomistic_mode_enabled = False

        def _pool_graph_features(x_tensor, batch_tensor, data=None):
            # x_tensor is (num_nodes_in_batch, hidden_dim)
            # data field is for a priori metadata to condition on
            if self.graph_pool is not None:
                pooled = self.graph_pool(x_tensor, batch_tensor, data) # (num_graphs, R, C)
                return pooled.reshape(pooled.shape[0], -1)  # (num_graphs, R * C)

            # legacy global reductions
            if batch_tensor is None:
                if self.graph_pool_reduction == "mean":
                    return x_tensor.mean(dim=0, keepdim=True)
                if self.graph_pool_reduction == "max":
                    return x_tensor.max(dim=0, keepdim=True).values
                return x_tensor.sum(dim=0, keepdim=True)
            return self.graph_pool_fn(x_tensor, batch_tensor.to(x_tensor.device))

        self._pool_graph_features = _pool_graph_features

        # Option to only train final property layers.
        self.freeze_conv = freeze_conv
        # Option to set initially large output bias (UQ).
        self.initial_bias = initial_bias

        # Specify global attention usage: specify input embedding dims and edge embedding dims;
        # if model can handle edge features, enforce use of relative edge encodings
        if self.global_attn_engine:
            self.use_global_attn = True
            self.embed_dim = hidden_dim
            self.edge_embed_dim = (
                hidden_dim
                if self.global_attn_engine == "GPS"
                else (
                    self.edge_dim
                    if hasattr(self, "edge_dim") and self.edge_dim is not None
                    else None
                )
            )
            if self.is_edge_model and self.global_attn_engine == "GPS":
                if "edge_attr" not in self.input_args:
                    self.input_args += ", edge_attr"
                if "edge_attr" not in self.conv_args:
                    self.conv_args += ", edge_attr"
        else:
            self.use_global_attn = False
            # ensure that all inputs maintain original dimensionality if gps is turned off
            self.embed_dim = input_dim
            self.edge_embed_dim = (
                self.edge_dim
                if (hasattr(self, "edge_dim") and (self.edge_dim is not None))
                else None
            )

        self.use_encodings = (
            False  # provision to decouple encodings from globalAtt later
        )

        # Specify learnable embeddings
        if self.use_global_attn or self.use_encodings:
            if self.global_attn_engine == "GPS":
                self.pos_emb = Linear(self.pe_dim, self.hidden_dim, bias=False)
            if self.input_dim:
                self.node_emb = Linear(self.input_dim, self.hidden_dim, bias=False)
                if self.global_attn_engine == "GPS":
                    self.node_lin = Linear(
                        2 * self.hidden_dim, self.hidden_dim, bias=False
                    )
            if self.is_edge_model and self.global_attn_engine == "GPS":
                self.rel_pos_emb = Linear(self.pe_dim, self.hidden_dim, bias=False)
                if self.use_edge_attr:
                    self.edge_emb = Linear(self.edge_dim, self.hidden_dim, bias=False)
                    self.edge_lin = Linear(
                        2 * self.hidden_dim, self.hidden_dim, bias=False
                    )

        # Optional FiLM-like conditioning with graph-level features (data.graph_attr).
        # Lazily initialized on first use to avoid extra config wiring; only scalar (invariant) node channels are modulated.
        self.graph_conditioner = None
        self.graph_concat_projector = None
        self.graph_concat_projector_in_dim = None
        self.graph_pool_projector = None
        self.graph_pool_projector_in_dim = None

        self._init_conv()
        if self.freeze_conv:
            self._freeze_conv()
        self._multihead()
        if self.initial_bias is not None:
            self._set_bias()

        self.conv_checkpointing = False

    def _apply_global_attn(self, mpnn, irreps=None):
        # choose to use global attention or mpnn
        if self.use_global_attn:
            # specify global attention engine; use this to support more engines in future
            if self.global_attn_engine == "GPS":
                return HydraGPSConv(
                    channels=self.hidden_dim,
                    conv=None if self.attn_only else mpnn,
                    heads=self.global_attn_heads,
                    dropout=self.global_attn_dropout,
                    attn_type=self.global_attn_type,
                )
            if self.global_attn_engine == "EquivariantTransformer":
                if not hasattr(self, "equivariant_attn_adapter_type"):
                    raise ValueError(
                        f"{self.__class__.__name__} does not yet support "
                        "EquivariantTransformer"
                    )
                return EquivariantLocalGlobalConv(
                    channels=self.hidden_dim,
                    conv=mpnn,
                    mpnn_type=self.equivariant_attn_adapter_type,
                    heads=self.global_attn_heads,
                    lmax=self.equivariant_attn_lmax,
                    num_radial=self.equivariant_attn_num_radial,
                    num_hidden_layers=self.equivariant_attn_num_hidden_layers,
                    feedforward_multiplier=(
                        self.equivariant_attn_feedforward_multiplier
                    ),
                    allow_scalar_only=self.equivariant_attn_allow_scalar_only,
                    require_tensor_coupling=(
                        self.equivariant_attn_require_tensor_coupling
                    ),
                    local_equivariance=self.equivariance,
                    chunk_size=self.equivariant_attn_chunk_size,
                    periodic=self.equivariant_attn_periodic,
                    periodic_replication=(self.equivariant_attn_periodic_replication),
                    coupling_mode=self.equivariant_attn_coupling_mode,
                    irreps=irreps,
                )
            raise ValueError(
                f"Unknown global attention engine: {self.global_attn_engine}"
            )
        else:
            return mpnn

    def _ensure_graph_conditioner(self, graph_attr_dim: int, device):
        """Instantiate (or move) graph conditioner to the active device."""
        if self.graph_conditioner is None:
            hidden = max(self.hidden_dim, graph_attr_dim)
            self.graph_conditioner = Sequential(
                Linear(graph_attr_dim, hidden),
                self.activation_function,
                Linear(hidden, 2 * self.hidden_dim),
            )
        if self.graph_conditioner[0].weight.device != device:
            self.graph_conditioner = self.graph_conditioner.to(device)

    def _ensure_graph_concat_projector(
        self, graph_attr_dim: int, channel_dim: int, device, dtype=None
    ):
        """Instantiate (or move) concat projector used when conditioning_mode='concat_node'."""
        in_dim = channel_dim + graph_attr_dim
        if (self.graph_concat_projector is None) or (
            self.graph_concat_projector_in_dim != in_dim
        ):
            self.graph_concat_projector = Linear(in_dim, channel_dim)
            self.graph_concat_projector_in_dim = in_dim
        if (self.graph_concat_projector.weight.device != device) or (
            dtype is not None and self.graph_concat_projector.weight.dtype != dtype
        ):
            self.graph_concat_projector = self.graph_concat_projector.to(
                device=device, dtype=dtype
            )

    def _ensure_graph_pool_projector(
        self, graph_attr_dim: int, channel_dim: int, device, dtype=None
    ):
        """Instantiate (or move) projector used when conditioning_mode='fuse_pool'."""
        in_dim = channel_dim + graph_attr_dim
        if (self.graph_pool_projector is None) or (
            self.graph_pool_projector_in_dim != in_dim
        ):
            self.graph_pool_projector = Sequential(
                Linear(in_dim, channel_dim),
                self.activation_function,
                Linear(channel_dim, channel_dim),
            )
            self.graph_pool_projector_in_dim = in_dim
        if (self.graph_pool_projector[0].weight.device != device) or (
            dtype is not None and self.graph_pool_projector[0].weight.dtype != dtype
        ):
            self.graph_pool_projector = self.graph_pool_projector.to(
                device=device, dtype=dtype
            )

    def _apply_graph_conditioning(self, inv_node_feat, batch, data):
        """Apply graph_attr conditioning (FiLM, concat_node, or defer to fuse_pool) to invariant node channels."""
        if not self.use_graph_attr_conditioning:
            return inv_node_feat

        if not hasattr(data, "graph_attr") or data.graph_attr is None:
            raise ValueError(
                "use_graph_attr_conditioning=True but data.graph_attr is missing."
            )

        graph_attr = data.graph_attr

        graph_attr = graph_attr.to(
            device=inv_node_feat.device, dtype=inv_node_feat.dtype
        )

        # Batch can be None for single-graph inputs; create a dummy batch in that case.
        if batch is None:
            batch = torch.zeros(
                inv_node_feat.size(0), device=inv_node_feat.device, dtype=torch.long
            )

        num_graphs = int(batch.max().item() + 1)

        # Normalize graph_attr to [num_graphs, feat_dim] for downstream broadcasting.
        if graph_attr.dim() == 1:
            if graph_attr.numel() % num_graphs == 0:
                feat_dim = graph_attr.numel() // num_graphs
                graph_attr = graph_attr.view(num_graphs, feat_dim)
            else:
                raise ValueError(
                    f"One-dimensional graph_attr with numel={graph_attr.numel()} is not divisible by num_graphs={num_graphs}."
                )
        elif graph_attr.dim() == 2:
            if graph_attr.size(0) != num_graphs:
                raise ValueError(
                    f"graph_attr first dim {graph_attr.size(0)} does not match num_graphs={num_graphs}."
                )
        else:
            raise ValueError(
                f"Unsupported graph_attr ndim={graph_attr.dim()}; expected 1/2."
            )

        if self.graph_attr_conditioning_mode == "film":
            self._ensure_graph_conditioner(graph_attr.size(-1), inv_node_feat.device)

            # FiLM: inv = (1 + scale) * inv + shift, scale/shift are per-graph then broadcast by batch.
            scale_shift = self.graph_conditioner(graph_attr)
            scale, shift = scale_shift.split(self.hidden_dim, dim=-1)
            scale = torch.tanh(scale)  # keep modulation bounded

            channel_dim = inv_node_feat.size(-1)
            scale_b = scale[batch]
            shift_b = shift[batch]
            if channel_dim != self.hidden_dim:
                if channel_dim % self.hidden_dim != 0:
                    raise ValueError(
                        f"Graph conditioning expects channels divisible by hidden_dim (got {channel_dim} vs {self.hidden_dim})."
                    )
                factor = channel_dim // self.hidden_dim
                scale_b = scale_b.repeat_interleave(factor, dim=-1)
                shift_b = shift_b.repeat_interleave(factor, dim=-1)

            return inv_node_feat * (1 + scale_b) + shift_b

        if self.graph_attr_conditioning_mode == "concat_node":
            channel_dim = inv_node_feat.size(-1)
            self._ensure_graph_concat_projector(
                graph_attr_dim=graph_attr.size(-1),
                channel_dim=channel_dim,
                device=inv_node_feat.device,
                dtype=inv_node_feat.dtype,
            )
            graph_attr_b = graph_attr[batch]
            if inv_node_feat.size(0) != graph_attr_b.size(0):
                raise RuntimeError(
                    f"Graph conditioning dimension mismatch: inv_node_feat has "
                    f"{inv_node_feat.size(0)} rows but batch has {graph_attr_b.size(0)} "
                    f"nodes. This typically means the MPNN dropped isolated nodes "
                    f"(nodes with no edges within the radius cutoff). "
                    f"inv_node_feat.shape={list(inv_node_feat.shape)}, "
                    f"graph_attr_b.shape={list(graph_attr_b.shape)}"
                )
            fused = torch.cat([inv_node_feat, graph_attr_b], dim=-1)
            return self.graph_concat_projector(fused)

        if self.graph_attr_conditioning_mode == "fuse_pool":
            # Pool-level fusion is applied later; leave node features unchanged here.
            return inv_node_feat

        raise ValueError(
            f"Unsupported graph_attr_conditioning_mode: {self.graph_attr_conditioning_mode}"
        )

    def _apply_graph_pool_conditioning(self, x_graph, data):
        """Fuse pooled graph embedding with graph_attr when conditioning_mode='fuse_pool'."""
        if not self.use_graph_attr_conditioning:
            return x_graph
        if self.graph_attr_conditioning_mode != "fuse_pool":
            return x_graph
        if not hasattr(data, "graph_attr") or data.graph_attr is None:
            raise ValueError(
                "use_graph_attr_conditioning=True but data.graph_attr is missing."
            )

        graph_attr = data.graph_attr
        num_graphs = x_graph.size(0)

        if graph_attr.dim() == 1:
            # If length matches num_graphs * feat_dim, reshape to [num_graphs, feat_dim].
            if graph_attr.numel() % num_graphs == 0:
                feat_dim = graph_attr.numel() // num_graphs
                graph_attr = graph_attr.view(num_graphs, feat_dim)
            else:
                raise ValueError(
                    f"One-dimensional graph attribute with graph_attr.numel()={graph_attr.numel()} is not divisible by num_graphs={num_graphs}."
                )
        elif graph_attr.dim() == 2:
            if graph_attr.size(0) != num_graphs:
                raise ValueError(
                    f"graph_attr batch size does not match pooled graph embeddings: graph_attr={tuple(graph_attr.size())}, num_graphs={num_graphs}"
                )
        else:
            raise ValueError(
                f"Unsupported graph_attr ndim={graph_attr.dim()}; expected 1/2."
            )

        # Preserve the model/input dtype to avoid mixed precision mismatches under fp64 runs.
        graph_attr = graph_attr.to(device=x_graph.device, dtype=x_graph.dtype)

        self._ensure_graph_pool_projector(
            graph_attr_dim=graph_attr.size(-1),
            channel_dim=x_graph.size(-1),
            device=x_graph.device,
            dtype=x_graph.dtype,
        )

        # graph_attr is per-graph; assume batch aligns with x_graph rows
        if graph_attr.size(0) != num_graphs:
            raise ValueError(
                f"graph_attr batch size does not match pooled graph embeddings: "
                f"graph_attr={tuple(graph_attr.size())}, x_graph={tuple(x_graph.size())}, num_graphs={num_graphs}"
            )

        fused = torch.cat([x_graph, graph_attr], dim=-1)
        return self.graph_pool_projector(fused)

    def _init_conv(self):
        self.graph_convs.append(
            self._apply_global_attn(
                self.get_conv(
                    self.embed_dim, self.hidden_dim, edge_dim=self.edge_embed_dim
                )
            )
        )
        self.feature_layers.append(BatchNorm(self.hidden_dim))
        for _ in range(self.num_conv_layers - 1):
            self.graph_convs.append(
                self._apply_global_attn(
                    self.get_conv(
                        self.hidden_dim, self.hidden_dim, edge_dim=self.edge_embed_dim
                    )
                )
            )
            self.feature_layers.append(BatchNorm(self.hidden_dim))

    def configure_input_feature_encoders(self, encodings: list[dict] | None) -> None:
        """Build schema-configured encoders for arbitrary scalar node inputs."""
        self.input_feature_encoding_config = list(encodings or [])
        for index, encoding in enumerate(self.input_feature_encoding_config):
            if encoding["type"] == "embedding":
                self.input_feature_encoders[str(index)] = Embedding(
                    encoding["num_categories"], encoding["embedding_dim"]
                )

    @staticmethod
    def _atomic_numbers(data) -> torch.Tensor:
        """Return canonical atomic numbers for native atomistic encoders."""
        if not hasattr(data, "atomic_numbers") or data.atomic_numbers is None:
            raise ValueError("native atomistic encoding requires data.atomic_numbers")
        values = data.atomic_numbers
        if not torch.is_tensor(values):
            raise TypeError("data.atomic_numbers must be a torch.Tensor")
        return values.long().view(-1)

    def _input_node_features(self, data) -> torch.Tensor:
        """Apply configured categorical encoders to raw named node features."""
        if not self.input_feature_encoding_config:
            return data.x
        pieces = []
        cursor = 0
        for index, encoding in enumerate(self.input_feature_encoding_config):
            start = encoding["start"]
            if start > cursor:
                pieces.append(data.x[:, cursor:start])
            raw = data.x[:, start]
            rounded = raw.round()
            if not torch.equal(raw, rounded):
                raise TypeError(
                    f"encoded node feature '{encoding['name']}' must contain integers"
                )
            values = rounded.long()
            minimum = encoding["min_value"]
            maximum = minimum + encoding["num_categories"] - 1
            if values.numel() and not torch.all(
                (values >= minimum) & (values <= maximum)
            ):
                raise ValueError(
                    f"encoded node feature '{encoding['name']}' must satisfy "
                    f"{minimum} <= value <= {maximum}"
                )
            category_indices = values - minimum
            if encoding["type"] == "embedding":
                pieces.append(self.input_feature_encoders[str(index)](category_indices))
            else:
                pieces.append(
                    F.one_hot(
                        category_indices, num_classes=encoding["num_categories"]
                    ).float()
                )
            cursor = start + encoding["dim"]
        if cursor < data.x.shape[1]:
            pieces.append(data.x[:, cursor:])
        return torch.cat(pieces, dim=1)

    def _embedding(self, data):
        if not hasattr(data, "edge_shifts"):
            data.edge_shifts = torch.zeros(
                (data.edge_index.size(1), 3), device=data.edge_index.device
            )
        conv_args = {"edge_index": data.edge_index.to(torch.long)}
        if self.use_global_attn:
            conv_args["graph_batch"] = getattr(data, "batch", None)
        if self.use_edge_attr:
            assert (
                data.edge_attr is not None
            ), "Data must have edge attributes if use_edge_attributes is set."
            conv_args.update({"edge_attr": data.edge_attr})

        node_features = self._input_node_features(data)
        if self.use_global_attn:
            if self.global_attn_engine == "EquivariantTransformer":
                if not self.input_dim:
                    raise ValueError(
                        "EquivariantTransformer requires invariant node features"
                    )
                node_features = node_features.to(self.node_emb.weight.dtype)
                return self.node_emb(node_features), data.pos, conv_args
            # encode node positional embeddings
            x = self.pos_emb(data.pe)
            # if node features are available, generate mebeddings, concatenate with positional embeddings and map to hidden dim
            if self.input_dim:
                node_features = node_features.to(self.node_emb.weight.dtype)
                x = torch.cat((self.node_emb(node_features), x), 1)
                x = self.node_lin(x)
            # repeat for edge features and relative edge encodings
            if self.is_edge_model:
                e = self.rel_pos_emb(data.rel_pe)
                if self.use_edge_attr:
                    e = torch.cat((self.edge_emb(conv_args["edge_attr"]), e), 1)
                    e = self.edge_lin(e)
                conv_args.update({"edge_attr": e})
            return x, data.pos, conv_args
        else:
            return node_features, data.pos, conv_args

    def _equivariant_attention_geometry(self, data):
        """Collect global-attention geometry under the configured PBC policy."""
        batch = (
            data.batch
            if data.batch is not None
            else torch.zeros(
                data.pos.shape[0], dtype=torch.long, device=data.pos.device
            )
        )
        has_periodic_edges = hasattr(data, "edge_shifts") and torch.any(
            data.edge_shifts != 0
        )
        if has_periodic_edges and not self.equivariant_attn_periodic:
            raise ValueError(
                "nonzero periodic edge shifts require " "equivariant_attn_periodic=true"
            )
        geometry = {"positions": data.pos, "graph_batch": batch}
        if self.equivariant_attn_periodic:
            if not hasattr(data, "cell") or not hasattr(data, "pbc"):
                raise ValueError(
                    "periodic equivariant attention requires data.cell and data.pbc"
                )
            geometry.update({"cell": data.cell, "pbc": data.pbc})
        return geometry

    def _freeze_conv(self):
        for module in [self.graph_convs, self.feature_layers]:
            for layer in module:
                for param in layer.parameters():
                    param.requires_grad = False

    def _set_bias(self):
        for head, type in zip(self.heads_NN, self.head_type):
            # FIXME: we only currently enable this for graph outputs.
            if type == "graph":
                # Set the bias of the last linear layer to a large value (UQ)
                head[-1].bias.data.fill_(self.initial_bias)

    def _init_node_conv(self):
        # *******convolutional layers for node level predictions*******#
        # two ways to implement node features from here:
        # 1. one graph for all node features
        # 2. one graph for one node features (currently implemented)
        nodeconfiglist = self.config_heads["node"]
        assert (
            self.num_branches == len(nodeconfiglist) or self.num_branches == 1
        ), "asumming node head has the same branches as graph head, if any"
        for branchdict in nodeconfiglist:
            # only support conv for all node branches
            if branchdict["architecture"]["type"] != "conv":
                return
        node_feature_ind = [
            i for i, head_type in enumerate(self.head_type) if head_type == "node"
        ]
        if len(node_feature_ind) == 0:
            return

        for branchdict in nodeconfiglist:
            branchtype = branchdict["type"]
            brancharct = branchdict["architecture"]
            num_conv_layers_node = brancharct["num_headlayers"]
            hidden_dim_node = brancharct["dim_headlayers"]

            convs_node_hidden = ModuleList()
            batch_norms_node_hidden = ModuleList()
            convs_node_output = ModuleList()
            batch_norms_node_output = ModuleList()

            # In this part, each head has same number of convolutional layers, but can have different output dimension
            if "last_layer" in inspect.signature(self.get_conv).parameters:
                convs_node_hidden.append(
                    self.get_conv(self.hidden_dim, hidden_dim_node[0], last_layer=False)
                )
            else:
                convs_node_hidden.append(
                    self.get_conv(self.hidden_dim, hidden_dim_node[0])
                )
            batch_norms_node_hidden.append(BatchNorm(hidden_dim_node[0]))
            for ilayer in range(num_conv_layers_node - 1):
                # This check is needed because the "get_conv" method of SCFStack takes one additional argument called last_layer
                if "last_layer" in inspect.signature(self.get_conv).parameters:
                    convs_node_hidden.append(
                        self.get_conv(
                            hidden_dim_node[ilayer],
                            hidden_dim_node[ilayer + 1],
                            last_layer=False,
                        )
                    )
                else:
                    convs_node_hidden.append(
                        self.get_conv(
                            hidden_dim_node[ilayer], hidden_dim_node[ilayer + 1]
                        )
                    )
                batch_norms_node_hidden.append(BatchNorm(hidden_dim_node[ilayer + 1]))
            for ihead in node_feature_ind:
                # This check is needed because the "get_conv" method of SCFStack takes one additional argument called last_layer
                if "last_layer" in inspect.signature(self.get_conv).parameters:
                    convs_node_output.append(
                        self.get_conv(
                            hidden_dim_node[-1],
                            self.head_dims[ihead] * (1 + self.var_output),
                            last_layer=True,
                        )
                    )
                else:
                    convs_node_output.append(
                        self.get_conv(
                            hidden_dim_node[-1],
                            self.head_dims[ihead] * (1 + self.var_output),
                        )
                    )
                batch_norms_node_output.append(
                    BatchNorm(self.head_dims[ihead] * (1 + self.var_output))
                )
            self.convs_node_hidden[branchtype] = convs_node_hidden
            self.batch_norms_node_hidden[branchtype] = batch_norms_node_hidden
            self.convs_node_output[branchtype] = convs_node_output
            self.batch_norms_node_output[branchtype] = batch_norms_node_output

    def _multihead(self):
        # typename = config_heads_type["type"]
        # self.multiheads[typename]=Module()
        # self.multiheads[typename].heads_NN=ModuleList()

        self.graph_shared = ModuleDict({})
        ############multiple heads/taks################
        # shared dense layers for heads with graph level output
        dim_sharedlayers = 0
        self.num_branches = 1
        # input width each graph head sees, which is the pooled width when the trunk is bypassed
        self.graph_head_input_dim = {}

        if "graph" in self.config_heads:
            self.num_branches = len(self.config_heads["graph"])
            for branchdict in self.config_heads["graph"]:
                branchtype = branchdict["type"]
                dim_sharedlayers = branchdict["architecture"]["dim_sharedlayers"]
                num_sharedlayers = branchdict["architecture"]["num_sharedlayers"]
                if num_sharedlayers < 0:
                    raise ValueError(
                        f"num_sharedlayers must be non-negative, got {num_sharedlayers}"
                    )

                if num_sharedlayers == 0:
                    # bypass the shared trunk so the head network takes the pooled graph embedding directly
                    self.graph_shared[branchtype] = Identity()
                    self.graph_head_input_dim[branchtype] = self.pooled_dim
                    continue

                denselayers = []
                denselayers.append(Linear(self.pooled_dim, dim_sharedlayers))
                denselayers.append(self.activation_function)

                for ishare in range(num_sharedlayers - 1):
                    denselayers.append(Linear(dim_sharedlayers, dim_sharedlayers))
                    denselayers.append(self.activation_function)
                self.graph_shared[branchtype] = Sequential(*denselayers)
                self.graph_head_input_dim[branchtype] = dim_sharedlayers

        if "node" in self.config_heads:
            self._init_node_conv()

        inode_feature = 0
        for ihead in range(self.num_heads):
            # mlp for each head output
            head_NN = ModuleDict({})
            if self.head_type[ihead] == "graph":
                for branchdict in self.config_heads["graph"]:
                    branchtype = branchdict["type"]
                    brancharct = branchdict["architecture"]
                    num_head_hidden = brancharct["num_headlayers"]
                    dim_head_hidden = brancharct["dim_headlayers"]
                    if num_head_hidden < 1:
                        # the first head layer is always built so 0 behaves exactly like 1
                        logging.warning(
                            f"num_headlayers={num_head_hidden} is not supported and is "
                            "treated as 1; set num_headlayers to len(dim_headlayers)"
                        )
                    denselayers = []
                    denselayers.append(
                        Linear(self.graph_head_input_dim[branchtype], dim_head_hidden[0])
                    )
                    denselayers.append(self.activation_function)
                    for ilayer in range(num_head_hidden - 1):
                        denselayers.append(
                            Linear(dim_head_hidden[ilayer], dim_head_hidden[ilayer + 1])
                        )
                        denselayers.append(self.activation_function)
                    denselayers.append(
                        Linear(
                            dim_head_hidden[-1],
                            self.head_dims[ihead] * (1 + self.var_output),
                        )
                    )
                    head_NN[branchtype] = Sequential(*denselayers)
            elif self.head_type[ihead] == "node":
                for branchdict in self.config_heads["node"]:
                    branchtype = branchdict["type"]
                    brancharct = branchdict["architecture"]
                    hidden_dim_node = brancharct["dim_headlayers"]
                    node_NN_type = brancharct["type"]
                    if node_NN_type == "mlp" or node_NN_type == "mlp_per_node":
                        self.num_mlp = 1 if node_NN_type == "mlp" else self.num_nodes
                        if node_NN_type == "mlp_per_node":
                            assert (
                                self.num_nodes is not None
                            ), "num_nodes must be provided for mlp_per_node; use 'mlp' for variable-size graphs"
                        head_NN[branchtype] = MLPNode(
                            self.hidden_dim,
                            self.head_dims[ihead] * (1 + self.var_output),
                            self.num_mlp,
                            hidden_dim_node,
                            node_NN_type,
                            self.activation_function,
                            num_nodes=(
                                self.num_nodes
                                if node_NN_type == "mlp_per_node"
                                else None
                            ),
                        )
                    elif node_NN_type == "conv":
                        head_NN[branchtype] = ModuleList()
                        for conv, batch_norm in zip(
                            self.convs_node_hidden[branchtype],
                            self.batch_norms_node_hidden[branchtype],
                        ):
                            head_NN[branchtype].append(conv)
                            head_NN[branchtype].append(batch_norm)
                        head_NN[branchtype].append(
                            self.convs_node_output[branchtype][inode_feature]
                        )
                        head_NN[branchtype].append(
                            self.batch_norms_node_output[branchtype][inode_feature]
                        )
                        inode_feature += 1
                    else:
                        raise ValueError(
                            "Unknown head NN structure for node features"
                            + node_NN_type
                            + "; currently only support 'mlp', 'mlp_per_node' or 'conv' (can be set with config['NeuralNetwork']['Architecture']['output_heads']['node']['type'], e.g., ./examples/ci_multihead.json)"
                        )
            else:
                raise ValueError(
                    "Unknown head type"
                    + self.head_type[ihead]
                    + "; currently only support 'graph' or 'node'"
                )
            self.heads_NN.append(head_NN)

    def enable_conv_checkpointing(self):
        print_master("Enabling checkpointing")
        self.conv_checkpointing = True

    def _postprocess_conv_output(self, inv_node_feat, batch, data, feat_layer):
        """Apply HydraGNN processing after one convolution layer.

        Monolithic external backbones skip the generic normalization and
        activation because their encoder output is already final, but explicit
        graph conditioning must still affect that output.
        """
        if getattr(self, "use_graph_attr_conditioning", False):
            inv_node_feat = self._apply_graph_conditioning(inv_node_feat, batch, data)
        if getattr(self, "skip_post_conv_processing", False):
            return inv_node_feat
        return self.activation_function(feat_layer(inv_node_feat))

    def encode(self, data):
        """Run the message-passing trunk and pooling, returning node embeddings v and graph embedding G."""

        # Pure extraction of the encoder half of forward(), which now calls it. Split out so a
        # sequential decoder (hydragnn/decoders/) can consume v and G without the multihead
        # decoder running. Nothing about the computation changed.
        ### encoder part ####
        tr.start("enc_forward")
        inv_node_feat, equiv_node_feat, conv_args = self._embedding(data)

        # Prepare batch indexing for graph conditioning (handles single-graph case gracefully).
        batch_for_cond = (
            data.batch if hasattr(data, "batch") and data.batch is not None else None
        )

        for conv, feat_layer in zip(self.graph_convs, self.feature_layers):
            if not self.conv_checkpointing:
                inv_node_feat, equiv_node_feat = conv(
                    inv_node_feat=inv_node_feat,
                    equiv_node_feat=equiv_node_feat,
                    **conv_args,
                )
            else:
                inv_node_feat, equiv_node_feat = checkpoint(
                    conv,
                    use_reentrant=False,
                    inv_node_feat=inv_node_feat,
                    equiv_node_feat=equiv_node_feat,
                    **conv_args,
                )

            # External/monolithic backbones may already have completed their
            # encoder in ``_embedding``.  Their identity conv must be a genuine
            # no-op rather than an extra HydraGNN conditioning/activation step.
            inv_node_feat = self._postprocess_conv_output(
                inv_node_feat, batch_for_cond, data, feat_layer
            )

        x = inv_node_feat
        tr.stop("enc_forward")
        # shared dense layers for graph level output
        if data.batch is None:
            x_graph = self._pool_graph_features(x, None, data)
            # individual samplers
            data.batch = data.x * 0
        else:
            x_graph = self._pool_graph_features(x, data.batch, data)

        # A node-only model does not consume the pooled representation.  Do not
        # run a pool conditioner whose parameters cannot contribute to its loss.
        if "graph" in self.head_type:
            x_graph = self._apply_graph_pool_conditioning(x_graph, data)

        # x is (num_nodes_in_batch, hidden_dim), x_graph is (num_graphs, pooled_dim); the node
        # heads still need equiv_node_feat and conv_args, so they are returned alongside
        return x, x_graph, equiv_node_feat, conv_args

    def encode_layer_states(self, data):
        """Node features after every message-passing layer, for decoders that read each layer (DeepDFT probes)."""

        # The same embedding and conv loop as encode(), which is left unchanged; each state is what the
        # next layer receives. Returns two lists over layers: inv_node_feat of shape
        # (num_nodes_in_batch, hidden_dim) and the backbone's equiv_node_feat, whose shape depends on the backbone.
        inv_node_feat, equiv_node_feat, conv_args = self._embedding(data)
        batch_for_cond = (
            data.batch if hasattr(data, "batch") and data.batch is not None else None
        )
        inv_states = []
        equiv_states = []
        for conv, feat_layer in zip(self.graph_convs, self.feature_layers):
            if not self.conv_checkpointing:
                inv_node_feat, equiv_node_feat = conv(
                    inv_node_feat=inv_node_feat,
                    equiv_node_feat=equiv_node_feat,
                    **conv_args,
                )
            else:
                inv_node_feat, equiv_node_feat = checkpoint(
                    conv,
                    use_reentrant=False,
                    inv_node_feat=inv_node_feat,
                    equiv_node_feat=equiv_node_feat,
                    **conv_args,
                )
            inv_node_feat = self._postprocess_conv_output(
                inv_node_feat, batch_for_cond, data, feat_layer
            )
            inv_states.append(inv_node_feat)
            equiv_states.append(equiv_node_feat)
        return inv_states, equiv_states

    def forward(self, data):
        x, x_graph, equiv_node_feat, conv_args = self.encode(data)
        tr.start("branch_forward")
        #### multi-head decoder part####
        outputs = []
        outputs_var = []
        # if no dataset_name, set it to be 0
        if not hasattr(data, "dataset_name"):
            setattr(data, "dataset_name", data.batch.unique() * 0)
        # datasetIDs = data.dataset_name.unique()
        datasetIDs = list(set(data.dataset_name))
        unique, node_counts = torch.unique_consecutive(data.batch, return_counts=True)
        for head_dim, headloc, type_head in zip(
            self.head_dims, self.heads_NN, self.head_type
        ):
            if type_head == "graph":
                out_dtype = x_graph.dtype
                head = torch.zeros(
                    (len(data.dataset_name), head_dim),
                    device=x.device,
                    dtype=out_dtype,
                )
                headvar = torch.zeros(
                    (len(data.dataset_name), head_dim * self.var_output),
                    device=x.device,
                    dtype=out_dtype,
                )
                if self.num_branches == 1:
                    x_graph_head = self.graph_shared["branch-0"](x_graph)
                    output_head = headloc["branch-0"](x_graph_head)
                    head = output_head[:, :head_dim]
                    headvar = output_head[:, head_dim:] ** 2
                else:
                    for ID in datasetIDs:
                        mask = data.dataset_name == ID
                        mask = mask[:, 0]
                        branchtype = f"branch-{ID.item()}"
                        # print("Pei debugging:", branchtype, data.dataset_name, mask, data.dataset_name[mask])
                        x_graph_head = self.graph_shared[branchtype](x_graph[mask, :])
                        output_head = headloc[branchtype](x_graph_head)
                        head[mask] = output_head[:, :head_dim].to(dtype=out_dtype)
                        headvar[mask] = (output_head[:, head_dim:] ** 2).to(
                            dtype=out_dtype
                        )
                outputs.append(head)
                outputs_var.append(headvar)
            else:
                # assuming all node types are the same
                node_NN_type = self.config_heads["node"][0]["architecture"]["type"]
                out_dtype = x.dtype
                head = torch.zeros(
                    (x.shape[0], head_dim), device=x.device, dtype=out_dtype
                )
                headvar = torch.zeros(
                    (x.shape[0], head_dim * self.var_output),
                    device=x.device,
                    dtype=out_dtype,
                )
                if self.num_branches == 1:
                    branchtype = "branch-0"
                    if node_NN_type == "conv":
                        inv_node_feat = x
                        equiv_node_feat_ = equiv_node_feat
                        for conv, batch_norm in zip(
                            headloc[branchtype][0::2], headloc[branchtype][1::2]
                        ):
                            inv_node_feat, equiv_node_feat_ = conv(
                                inv_node_feat=inv_node_feat,
                                equiv_node_feat=equiv_node_feat_,
                                **conv_args,
                            )
                            inv_node_feat = batch_norm(inv_node_feat)
                            inv_node_feat = self.activation_function(inv_node_feat)
                        x_node = inv_node_feat
                    else:
                        x_node = headloc[branchtype](x=x, batch=data.batch)
                    head = x_node[:, :head_dim]
                    headvar = x_node[:, head_dim:] ** 2
                else:
                    for ID in datasetIDs:
                        mask = data.dataset_name == ID
                        mask_nodes = torch.repeat_interleave(mask, node_counts)
                        branchtype = f"branch-{ID.item()}"
                        # print("Pei debugging:", branchtype, data.dataset_name, mask, data.dataset_name[mask])
                        if node_NN_type == "conv":
                            inv_node_feat = x[mask_nodes, :]
                            equiv_node_feat_ = equiv_node_feat[mask_nodes, :]
                            for conv, batch_norm in zip(
                                headloc[branchtype][0::2], headloc[branchtype][1::2]
                            ):
                                inv_node_feat, equiv_node_feat_ = conv(
                                    inv_node_feat=inv_node_feat,
                                    equiv_node_feat=equiv_node_feat_,
                                    **conv_args,
                                )
                                inv_node_feat = batch_norm(inv_node_feat)
                                inv_node_feat = self.activation_function(inv_node_feat)
                            x_node = inv_node_feat
                        else:
                            x_node = headloc[branchtype](
                                x=x[mask_nodes, :], batch=data.batch[mask_nodes]
                            )
                        head[mask_nodes] = x_node[:, :head_dim].to(dtype=out_dtype)
                        headvar[mask_nodes] = (x_node[:, head_dim:] ** 2).to(
                            dtype=out_dtype
                        )
                outputs.append(head)
                outputs_var.append(headvar)
        tr.stop("branch_forward")
        if self.var_output:
            return outputs, outputs_var
        return outputs

    def loss(
        self,
        pred,
        value,
        head_index,
        mask=None,
        mask_loc=None,
        target_dim=None,
        use_padding_mask=False,
        data=None,
    ):
        var = None
        if self.var_output:
            var = pred[1]
            pred = pred[0]

        # the composite loss provider (hydragnn/domain_losses/composite.py) may replace the prediction
        # the supervised loss sees, e.g. by dense trace normalization; its own terms get the raw one
        composite_loss = getattr(self, "composite_loss", None)
        raw_pred = pred
        if data is not None and composite_loss is not None:
            pred = composite_loss.transform_prediction(pred, data, self)

        if self.ilossweights_nll == 1:
            total, tasks = self.loss_nll(pred, value, head_index, var=var)
        elif self.ilossweights_hyperp == 1:
            total, tasks = self.loss_hpweighted(
                pred,
                value,
                head_index,
                mask=mask,
                mask_loc=mask_loc,
                target_dim=target_dim,
                use_padding_mask=use_padding_mask,
                var=var,
            )
        else:
            # unchanged from before: neither weighting mode selected returns nothing
            return None

        # extra terms of the composite loss provider, which need the batch; without data or without
        # the provider the result is unchanged
        if data is not None and composite_loss is not None:
            extra, report = composite_loss(raw_pred, data, self)
            if extra is not None:
                total = total + extra
            self.last_loss_components = dict(getattr(self, "last_loss_components", {}))
            self.last_loss_components.update(report)
        return total, tasks

    def loss_nll(self, pred, value, head_index, var=None):
        # negative log likelihood loss
        # uncertainty to weigh losses in https://openaccess.thecvf.com/content_cvpr_2018/papers/Kendall_Multi-Task_Learning_Using_CVPR_2018_paper.pdf
        # fixme: Pei said that right now this is never used
        raise ValueError("loss_nll() not ready yet")
        nll_loss = 0
        tasks_mseloss = []
        loss = GaussianNLLLoss()
        for ihead in range(self.num_heads):
            head_pre = pred[ihead][:, :-1]
            pred_shape = head_pre.shape
            head_val = value[head_index[ihead]]
            value_shape = head_val.shape
            if pred_shape != value_shape:
                head_val = torch.reshape(head_val, pred_shape)
            head_var = torch.exp(pred[ihead][:, -1])
            nll_loss += loss(head_pre, head_val, head_var)
            tasks_mseloss.append(F.mse_loss(head_pre, head_val))

        return nll_loss, tasks_mseloss, []

    # ----------------------------------------------------------------------------------------------------
    # new graph-level target masking treatment (Derek)

    @staticmethod
    def _decode_triangular_dim(length):
        """Return n with n(n+1)/2 == length (row-major upper-triangle length), else None."""

        import math

        # invert the triangular number; exact only when length is actually triangular
        n = (math.isqrt(8 * length + 1) - 1) // 2
        if n * (n + 1) // 2 == length:
            return n
        return None

    def _compact_target_indices(
        self,
        head_dim,
        compact_length,
        target_dim,
        device,
    ):
        """Return padded-vector indices corresponding to one compact graph target."""

        if target_dim is not None:
            target_dim = int(target_dim.item())

            # head_dim is the padded graph output length, e.g. N_pad**2 for density matrices.
            full_matrix_dim = int(head_dim ** 0.5)

            if (
                full_matrix_dim * full_matrix_dim == head_dim
                and target_dim * target_dim == compact_length
            ):
                # compact mask has shape (n_basis, n_basis), but target has shape (N_pad, N_pad).
                row_indices = torch.arange(target_dim, device=device).reshape(-1, 1)
                col_indices = torch.arange(target_dim, device=device).reshape(1, -1)

                # row-major indices select the physical upper-left block inside the padded target.
                return (row_indices * full_matrix_dim + col_indices).reshape(-1)

            # upper-triangle head: head_dim = T(N_pad), compact_length = T(target_dim).
            n_pad_triangular = self._decode_triangular_dim(head_dim)
            if (
                n_pad_triangular is not None
                and compact_length == target_dim * (target_dim + 1) // 2
            ):
                # row-major physical upper-triangle entries (i, j), 0 <= i <= j < target_dim.
                iu = torch.triu_indices(target_dim, target_dim, device=device) # (2, T(target_dim))
                rows = iu[0]
                cols = iu[1]

                # position of physical (i, j) within the row-major padded upper triangle.
                return rows * n_pad_triangular - (rows * (rows - 1)) // 2 + (cols - rows)

            if target_dim == compact_length:
                # 1D graph target: compact mask corresponds to the first target_dim vector entries.
                return torch.arange(target_dim, device=device)

        if compact_length > head_dim:
            raise ValueError("Compact mask has more entries than the corresponding graph output")

        # 1D graph target without an auxiliary target dimension.
        return torch.arange(compact_length, device=device)

    def _compact_or_padding_mask_loss(
        self,
        head_pre,
        head_val,
        ihead,
        mask=None,
        mask_loc=None,
        target_dim=None,
        use_padding_mask=False,
    ):
        """Compute loss for compact graph masks or reconstructed padding masks."""

        if not use_padding_mask:
            # Return to the legacy dense-mask path unless the provided mask is compact.
            if mask is None or mask_loc is None or mask.numel() == head_val.numel():
                return None

        if head_pre.dim() != 2:
            raise ValueError("Compact masks are supported only for graph-level outputs")

        # head_pre and head_val have shape (batch_size, head_dim) for graph-level outputs.
        batch_size = head_pre.shape[0]
        head_dim = head_pre.shape[1]
        device = head_pre.device

        # compact mask entries for all samples are concatenated into one 1D vector.
        mask_flat = None if mask is None else mask.reshape(-1).bool()

        if mask_loc is not None:
            mask_loc = mask_loc.to(device=device, dtype=torch.int64)
            if mask_loc.dim() == 1:
                mask_loc = mask_loc.reshape(1, -1)
            if mask_loc.shape[0] != batch_size:
                raise ValueError("mask_loc batch dimension does not match predictions")

            # mask_loc stores per-sample, per-head offsets; batching concatenates sample masks.
            mask_sample_size = mask_loc[:, -1]
            mask_sample_start = torch.cumsum(mask_sample_size, dim=0) - mask_sample_size
        elif not use_padding_mask:
            return None

        target_dim_flat = None
        if target_dim is not None:
            # For QMugs, target_dim is n_basis for each molecule in the batch.
            target_dim_flat = target_dim.reshape(-1).to(device=device)
            if target_dim_flat.shape[0] != batch_size:
                raise ValueError("target_dim batch dimension does not match predictions")

        selected_pred = []
        selected_val = []
        for isample in range(batch_size):
            sample_target_dim = None if target_dim_flat is None else target_dim_flat[isample]

            if mask_flat is not None:
                # Extract the compact mask for this sample and this output head.
                mask_start = int((mask_sample_start[isample] + mask_loc[isample, ihead]).item())
                mask_end = int((mask_sample_start[isample] + mask_loc[isample, ihead + 1]).item())
                sample_mask = mask_flat[mask_start:mask_end]
                compact_length = sample_mask.numel()
            else:
                # Reconstruct the unpadded physical size when no explicit test mask is stored.
                # Square heads are checked first so a coincidentally triangular N_pad**2 is
                # still treated as a full matrix (holds for the N_pad values used here).
                full_matrix_dim = int(head_dim ** 0.5)
                n_pad_triangular = self._decode_triangular_dim(head_dim)
                if (
                    sample_target_dim is not None
                    and full_matrix_dim * full_matrix_dim == head_dim
                ):
                    compact_length = int(sample_target_dim.item()) ** 2
                elif sample_target_dim is not None and n_pad_triangular is not None:
                    # upper-triangle head: physical compact length is T(target_dim).
                    sample_dim = int(sample_target_dim.item())
                    compact_length = sample_dim * (sample_dim + 1) // 2
                elif sample_target_dim is not None:
                    compact_length = int(sample_target_dim.item())
                else:
                    compact_length = head_dim
                sample_mask = None

            # Map compact entries to indices in the padded graph output vector.
            target_indices = self._compact_target_indices(
                head_dim=head_dim,
                compact_length=compact_length,
                target_dim=sample_target_dim,
                device=device,
            )
            if sample_mask is not None:
                if sample_mask.numel() != target_indices.numel():
                    raise ValueError("Compact mask length does not match selected target entries")

                # Apply the explicit compact mask inside the unpadded physical region.
                target_indices = target_indices[sample_mask]

            # Store selected entries; samples may have different n_basis and mask sizes.
            selected_pred.append(head_pre[isample, target_indices])
            selected_val.append(head_val[isample, target_indices])

        # Loss is computed over all selected scalar entries from all samples in the batch.
        selected_pred = torch.cat(selected_pred, dim=0)
        selected_val = torch.cat(selected_val, dim=0)
        if selected_pred.numel() == 0:
            raise ValueError("Mask selected zero graph-target entries")

        return self.loss_function(selected_pred, selected_val)

    # ----------------------------------------------------------------------------------------------------

    def loss_hpweighted(
        self,
        pred,
        value,
        head_index,
        mask=None,
        mask_loc=None,
        target_dim=None,
        use_padding_mask=False,
        var=None,
    ):
        # weights for different tasks as hyper-parameters
        tot_loss = 0
        tasks_loss = []
        # set when any head takes the compact or dense mask path below
        masked_loss_used = False
        for ihead in range(self.num_heads):
            head_pre = pred[ihead]
            pred_shape = head_pre.shape
            head_val = value[head_index[ihead]]

            # ########
            # print("==================== val shape BEFORE reshape:", head_val.shape)
            # print("==================== pred shape BEFORE reshape:", head_pre.shape)
            # ######

            value_shape = head_val.shape
            if pred_shape != value_shape:
                head_val = torch.reshape(head_val, pred_shape)

            if var is None:
                assert (
                    self.loss_function_type != "GaussianNLLLoss"
                ), "Expecting var for GaussianNLLLoss, but got None"

                # mask. Without a mask or padding mask the compact path returns None, so it is only
                # consulted when one is requested; unmasked calls keep upstream's input pattern
                compact_loss = None
                if (mask is not None or use_padding_mask) and self.head_type[ihead] == "graph":
                    compact_loss = self._compact_or_padding_mask_loss(
                        head_pre=head_pre,
                        head_val=head_val,
                        ihead=ihead,
                        mask=mask,
                        mask_loc=mask_loc,
                        target_dim=target_dim,
                        use_padding_mask=use_padding_mask,
                    )

                if compact_loss is not None:
                    masked_loss_used = True
                    tot_loss += compact_loss * self.loss_weights[ihead]
                    tasks_loss.append(compact_loss)

                elif mask is not None:
                    masked_loss_used = True

                    head_mask = mask[head_index[ihead]]
                    mask_shape = head_mask.shape

                    # ########
                    # print("==================== val shape after reshape:", head_val.shape)
                    # print("==================== pred shape after reshape:", head_pre.shape)
                    # print("==================== mask shape BEFORE reshape:", head_mask.shape)
                    # ########

                    if pred_shape != mask_shape:
                        head_mask = torch.reshape(head_mask, pred_shape)
                    head_mask = head_mask.bool()
                    
                    # ########
                    # print("==================== mask shape after reshape:", head_mask.shape)
                    # ########
                    
                    head_loss = self.loss_function(
                        head_pre[head_mask],
                        head_val[head_mask],
                    )

                    tot_loss += head_loss * self.loss_weights[ihead]
                    tasks_loss.append(head_loss)
                
                else: 
                    tot_loss += (
                        self.loss_function(head_pre, head_val) * self.loss_weights[ihead]
                    )
                    tasks_loss.append(self.loss_function(head_pre, head_val))
                
            else:
                head_var = var[ihead]
                tot_loss += (
                    self.loss_function(head_pre, head_val, head_var)
                    * self.loss_weights[ihead]
                )
                tasks_loss.append(self.loss_function(head_pre, head_val, head_var))

        if masked_loss_used:
            # Head-level report only. supervised_loss_report would also evaluate the loss once per
            # output column (N_pad**2 or T(N_pad) Python-level calls for a density-matrix head) and
            # on unmasked, padded entries, which the masked loss above deliberately excludes.
            self.last_loss_components = {
                f"supervised.head_{ihead}": {
                    "raw": head_loss.detach(),
                    "weight": float(self.loss_weights[ihead]),
                    "weighted": (float(self.loss_weights[ihead]) * head_loss).detach(),
                }
                for ihead, head_loss in enumerate(tasks_loss)
            }
        else:
            self.last_loss_components = supervised_loss_report(
                self, pred, value, head_index, tasks_loss, var=var
            )
        return tot_loss, tasks_loss

    def __str__(self):
        return "Base"


class MLPNode(Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        num_mlp,
        hidden_dim_node,
        node_type,
        activation_function,
        num_nodes=None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.node_type = node_type
        self.num_mlp = num_mlp
        self.num_nodes = num_nodes
        self.activation_function = activation_function

        self.mlp = ModuleList()
        for _ in range(self.num_mlp):
            denselayers = []
            denselayers.append(Linear(self.input_dim, hidden_dim_node[0]))
            denselayers.append(self.activation_function)
            for ilayer in range(len(hidden_dim_node) - 1):
                denselayers.append(
                    Linear(hidden_dim_node[ilayer], hidden_dim_node[ilayer + 1])
                )
                denselayers.append(self.activation_function)
            denselayers.append(Linear(hidden_dim_node[-1], output_dim))
            self.mlp.append(Sequential(*denselayers))

    def node_features_reshape(self, x, batch):
        """reshape x from [batch_size*num_nodes, num_features] to [batch_size, num_features, num_nodes]"""
        if self.num_nodes is None:
            raise ValueError(
                "num_nodes is required for mlp_per_node; use 'mlp' for variable-size graphs"
            )
        num_features = x.shape[1]
        batch_size = batch.max() + 1
        out = torch.zeros(
            (batch_size, num_features, self.num_nodes),
            dtype=x.dtype,
            device=x.device,
        )
        for inode in range(self.num_nodes):
            inode_index = [i for i in range(inode, batch.shape[0], self.num_nodes)]
            out[:, :, inode] = x[inode_index, :]
        return out

    def forward(self, x: torch.Tensor, batch: torch.Tensor):
        if self.node_type == "mlp":
            outs = self.mlp[0](x)
        else:
            if self.num_nodes is None:
                raise ValueError(
                    "num_nodes is required for mlp_per_node; use 'mlp' for variable-size graphs"
                )
            outs = torch.zeros(
                (x.shape[0], self.output_dim),
                dtype=x.dtype,
                device=x.device,
            )
            x_nodes = self.node_features_reshape(x, batch)
            for inode in range(self.num_nodes):
                inode_index = [i for i in range(inode, batch.shape[0], self.num_nodes)]
                outs[inode_index, :] = self.mlp[inode](x_nodes[:, :, inode])
        return outs

    def __str__(self):
        return "MLPNode"
