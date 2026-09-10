"""Symmetric pairwise graph decoder for the TopoRouter main model."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class PairwiseGraphDecoder(nn.Module):
    """Decode graph latents with an intrinsically symmetric pair MLP."""

    mask_fill_value = -20.0

    def __init__(
        self,
        latent_dim: int,
        max_nodes: int,
        node_query_dim: int,
        size_embedding_dim: int,
        pair_hidden_dim: int,
        dataset_embedding_dim: int = 0,
        target_query_dim: int = 0,
    ) -> None:
        super().__init__()
        positive = {
            "latent_dim": latent_dim,
            "max_nodes": max_nodes,
            "node_query_dim": node_query_dim,
            "size_embedding_dim": size_embedding_dim,
            "pair_hidden_dim": pair_hidden_dim,
        }
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in positive.values()):
            raise ValueError("core decoder dimensions must be positive integers")
        if max_nodes < 2:
            raise ValueError("max_nodes must be at least two")
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < 0
            for v in (dataset_embedding_dim, target_query_dim)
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
        self.context_dim = latent_dim + size_embedding_dim + dataset_embedding_dim + target_query_dim
        self.context_projection = nn.Sequential(
            nn.Linear(self.context_dim, node_query_dim),
            nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * node_query_dim, node_query_dim),
            nn.SiLU(),
            nn.Linear(node_query_dim, node_query_dim),
        )
        pair_dim = 3 * node_query_dim + self.context_dim
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_dim, pair_hidden_dim),
            nn.SiLU(),
            nn.Linear(pair_hidden_dim, pair_hidden_dim),
            nn.SiLU(),
            nn.Linear(pair_hidden_dim, 1),
        )
        self.density_head = nn.Linear(self.context_dim, 1)

    def _validate_optional(
        self,
        value: Tensor | None,
        expected_dim: int,
        name: str,
        batch_size: int,
        reference: Tensor,
    ) -> Tensor | None:
        if expected_dim == 0:
            if value is not None:
                raise ValueError(f"{name} was provided but configured dimension is zero")
            return None
        if value is None or value.shape != (batch_size, expected_dim):
            raise ValueError(f"{name} must have shape [B,{expected_dim}]")
        if value.device != reference.device or value.dtype != reference.dtype or not torch.isfinite(value).all():
            raise ValueError(f"{name} dtype/device/finiteness must match latent")
        return value

    def forward(
        self,
        latent: Tensor,
        requested_num_nodes: Tensor,
        node_mask: Tensor,
        dataset_embedding: Tensor | None = None,
        target_query: Tensor | None = None,
    ) -> Tensor:
        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(f"latent must have shape [B,{self.latent_dim}]")
        if not latent.is_floating_point() or not torch.isfinite(latent).all():
            raise ValueError("latent must be finite floating point")
        batch_size = latent.shape[0]
        if requested_num_nodes.shape != (batch_size,) or requested_num_nodes.dtype not in (torch.int32, torch.int64):
            raise ValueError("requested_num_nodes must be integer [B]")
        if requested_num_nodes.device != latent.device:
            requested_num_nodes = requested_num_nodes.to(latent.device)
        if torch.any(requested_num_nodes < 2) or torch.any(requested_num_nodes > self.max_nodes):
            raise ValueError(f"requested node counts must be in [2,{self.max_nodes}]")
        if node_mask.shape != (batch_size, self.max_nodes) or node_mask.dtype != torch.bool:
            raise ValueError("node_mask must be boolean [B,max_nodes]")
        if node_mask.device != latent.device:
            raise ValueError("node_mask device must match latent")
        expected_mask = torch.arange(self.max_nodes, device=latent.device).unsqueeze(0) < requested_num_nodes.unsqueeze(1)
        if not torch.equal(node_mask, expected_mask):
            raise ValueError("node_mask must exactly match requested_num_nodes")

        dataset_embedding = self._validate_optional(
            dataset_embedding, self.dataset_embedding_dim, "dataset_embedding", batch_size, latent
        )
        target_query = self._validate_optional(
            target_query, self.target_query_dim, "target_query", batch_size, latent
        )

        parts = [latent, self.size_embedding(requested_num_nodes)]
        if dataset_embedding is not None:
            parts.append(dataset_embedding)
        if target_query is not None:
            parts.append(target_query)
        raw_context = torch.cat(parts, dim=-1)
        node_context = self.context_projection(raw_context)
        queries = self.node_queries.unsqueeze(0).expand(batch_size, -1, -1)
        node_states = self.node_mlp(
            torch.cat((queries, node_context.unsqueeze(1).expand(-1, self.max_nodes, -1)), dim=-1)
        )

        hi = node_states.unsqueeze(2).expand(-1, -1, self.max_nodes, -1)
        hj = node_states.unsqueeze(1).expand(-1, self.max_nodes, -1, -1)
        graph_context = raw_context[:, None, None, :].expand(-1, self.max_nodes, self.max_nodes, -1)
        pair_features = torch.cat((hi + hj, torch.abs(hi - hj), hi * hj, graph_context), dim=-1)
        logits = self.pair_mlp(pair_features).squeeze(-1)
        logits = logits + self.density_head(raw_context).view(batch_size, 1, 1)
        logits = 0.5 * (logits + logits.transpose(-1, -2))

        valid = node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)
        diagonal = torch.eye(self.max_nodes, dtype=torch.bool, device=latent.device).unsqueeze(0)
        return logits.masked_fill(~valid | diagonal, self.mask_fill_value)


__all__ = ["PairwiseGraphDecoder"]
