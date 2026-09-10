"""State-layout-compatible fixed-size adjacency decoder.

Source project: TopSHD.
Source path: audited GraphDecoderFC compatibility behavior documented in
docs/CODEBASE_MAPPING.md.
Source snapshot: 465AF893F78BCFBFF0374A79F53D09DD2EF58612BF666AA9E40A2D60763DFB58.
Reuse status: reimplemented for compatibility.
Modifications: explicit symmetry, no-self-loop logits, optional caller node
mask, and preserved ``fc.weight``/``fc.bias``-only state layout.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class LegacyFixedDecoder(nn.Module):
    """Decode one latent directly to a fixed dense adjacency logit matrix."""

    mask_fill_value = -20.0

    def __init__(self, latent_dim: int, hidden_dim: int, max_nodes: int) -> None:
        super().__init__()
        for name, value in {
            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
            "max_nodes": max_nodes,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.max_nodes = max_nodes
        self.fc = nn.Linear(latent_dim, max_nodes * max_nodes)

    def forward(self, latent: Tensor, node_mask: Tensor | None = None) -> Tensor:
        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(f"latent must have shape [B,{self.latent_dim}]")
        batch_size = latent.shape[0]
        logits = self.fc(latent).reshape(batch_size, self.max_nodes, self.max_nodes)
        logits = 0.5 * (logits + logits.transpose(-1, -2))
        valid = torch.ones_like(logits, dtype=torch.bool)
        if node_mask is not None:
            if node_mask.shape != (batch_size, self.max_nodes) or node_mask.dtype != torch.bool:
                raise ValueError("node_mask must be boolean with shape [B,max_nodes]")
            valid = node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)
        diagonal = torch.eye(
            self.max_nodes, dtype=torch.bool, device=latent.device
        ).unsqueeze(0)
        return logits.masked_fill(~valid | diagonal, self.mask_fill_value)

