"""Requested-size node-query graph decoder.

Source project: TopSHD dynamic-size extension design.
Source path: legacy decoder limitations audited in docs/CODEBASE_MAPPING.md and
the new decoder contract in docs/ARCHITECTURE_DESIGN.md.
Source snapshot: 465AF893F78BCFBFF0374A79F53D09DD2EF58612BF666AA9E40A2D60763DFB58.
Reuse status: new implementation informed by the audited decoder interface.
Modifications: learned node queries, explicit size/context conditioning,
normalized inner-product logits, and exact requested-size masking.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class DynamicGraphDecoder(nn.Module):
    """Decode graph latents at heterogeneous requested node counts."""

    mask_fill_value = -20.0

    def __init__(
        self,
        latent_dim: int,
        max_nodes: int,
        node_query_dim: int,
        size_embedding_dim: int,
        dataset_embedding_dim: int = 0,
        target_query_dim: int = 0,
    ) -> None:
        super().__init__()
        dimensions = {
            "latent_dim": latent_dim,
            "max_nodes": max_nodes,
            "node_query_dim": node_query_dim,
            "size_embedding_dim": size_embedding_dim,
        }
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 1
            for value in dimensions.values()
        ):
            raise ValueError("core decoder dimensions must be positive integers")
        if max_nodes < 2:
            raise ValueError("max_nodes must be at least two")
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in (dataset_embedding_dim, target_query_dim)
        ):
            raise ValueError("optional context dimensions must be nonnegative integers")

        self.latent_dim = latent_dim
        self.max_nodes = max_nodes
        self.node_query_dim = node_query_dim
        self.dataset_embedding_dim = dataset_embedding_dim
        self.target_query_dim = target_query_dim
        self.node_queries = nn.Parameter(torch.empty(max_nodes, node_query_dim))
        nn.init.normal_(self.node_queries, std=1.0 / math.sqrt(node_query_dim))
        self.size_embedding = nn.Embedding(max_nodes + 1, size_embedding_dim)
        context_dim = (
            latent_dim + size_embedding_dim + dataset_embedding_dim + target_query_dim
        )
        self.context_projection = nn.Linear(context_dim, node_query_dim)
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * node_query_dim, node_query_dim),
            nn.SiLU(),
            nn.Linear(node_query_dim, node_query_dim),
        )

    def _validate_context(
        self,
        value: Tensor | None,
        expected_dim: int,
        name: str,
        batch_size: int,
    ) -> Tensor | None:
        if expected_dim == 0:
            if value is not None:
                raise ValueError(f"{name} was provided but its configured dimension is zero")
            return None
        if value is None or value.shape != (batch_size, expected_dim):
            raise ValueError(f"{name} must have shape [B,{expected_dim}]")
        return value

    def forward(
        self,
        latent: Tensor,
        requested_num_nodes: Tensor,
        node_mask: Tensor,
        dataset_embedding: Tensor | None = None,
        target_query: Tensor | None = None,
    ) -> Tensor:
        """Return symmetric logits with padding and diagonal fixed at -20."""

        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(f"latent must have shape [B,{self.latent_dim}]")
        batch_size = latent.shape[0]
        if requested_num_nodes.shape != (batch_size,) or requested_num_nodes.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("requested_num_nodes must be an integer tensor with shape [B]")
        if torch.any(requested_num_nodes < 2) or torch.any(
            requested_num_nodes > self.max_nodes
        ):
            raise ValueError(f"requested node counts must be in [2,{self.max_nodes}]")
        if node_mask.shape != (batch_size, self.max_nodes) or node_mask.dtype != torch.bool:
            raise ValueError("node_mask must be boolean with shape [B,max_nodes]")
        expected_mask = (
            torch.arange(self.max_nodes, device=node_mask.device).unsqueeze(0)
            < requested_num_nodes.to(node_mask.device).unsqueeze(1)
        )
        if not torch.equal(node_mask, expected_mask):
            raise ValueError("node_mask must exactly match requested_num_nodes")
        dataset_embedding = self._validate_context(
            dataset_embedding, self.dataset_embedding_dim, "dataset_embedding", batch_size
        )
        target_query = self._validate_context(
            target_query, self.target_query_dim, "target_query", batch_size
        )

        context_parts = [latent, self.size_embedding(requested_num_nodes.to(latent.device))]
        if dataset_embedding is not None:
            context_parts.append(dataset_embedding.to(latent.device))
        if target_query is not None:
            context_parts.append(target_query.to(latent.device))
        context = self.context_projection(torch.cat(context_parts, dim=-1))
        queries = self.node_queries.unsqueeze(0).expand(batch_size, -1, -1)
        context_per_node = context.unsqueeze(1).expand(-1, self.max_nodes, -1)
        node_states = self.node_mlp(torch.cat((queries, context_per_node), dim=-1))
        node_states = F.normalize(node_states, p=2, dim=-1, eps=1e-8)
        logits = torch.matmul(node_states, node_states.transpose(-1, -2))
        logits = logits * math.sqrt(self.node_query_dim)
        valid = node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)
        diagonal = torch.eye(
            self.max_nodes, dtype=torch.bool, device=latent.device
        ).unsqueeze(0)
        return logits.masked_fill(~valid | diagonal, self.mask_fill_value)

