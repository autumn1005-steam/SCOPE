"""Shared graph-decoder typing contract."""

from __future__ import annotations

from typing import Protocol

from torch import Tensor


class GraphDecoder(Protocol):
    """Protocol implemented by requested-size graph logit decoders."""

    max_nodes: int

    def __call__(
        self,
        latent: Tensor,
        requested_num_nodes: Tensor,
        node_mask: Tensor,
        dataset_embedding: Tensor | None = None,
        target_query: Tensor | None = None,
    ) -> Tensor:
        """Decode graph-level latents into masked symmetric adjacency logits."""
        ...

