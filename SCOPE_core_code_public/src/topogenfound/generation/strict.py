"""Closed strict graph discretization with no post-sampling calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import torch

from topogenfound.generation.decoder_bridge import DecodedAdjacencyBatch
from topogenfound.models.prototypes.records import canonical_json_sha256


class StrictProtocolError(RuntimeError):
    """Raised for any non-strict generation behavior."""


@dataclass(frozen=True)
class StrictProtocolConfig:
    protocol: Literal["strict"] = "strict"
    threshold: float = 0.5
    logit_shift: bool = False
    top_e: bool = False
    connectivity_repair: bool = False
    rejection_sampling: bool = False

    def __post_init__(self) -> None:
        if self.protocol != "strict" or self.threshold != 0.5:
            raise ValueError("Phase C requires strict protocol with threshold 0.5")
        if self.logit_shift or self.top_e or self.connectivity_repair or self.rejection_sampling:
            raise ValueError("enhanced graph operations are forbidden in strict mode")

    @property
    def config_hash(self) -> str:
        return canonical_json_sha256(asdict(self))


@dataclass(frozen=True)
class GeneratedGraphBatch:
    adjacency: torch.BoolTensor
    node_counts: torch.LongTensor
    edge_index_by_graph: tuple[torch.LongTensor, ...]
    latent_row_indices: torch.LongTensor
    graph_ids: tuple[str, ...]


class StrictGraphDiscretizer:
    """Apply the sole Phase C graph rule to valid upper-triangle probabilities."""

    def __init__(self, config: StrictProtocolConfig) -> None:
        if not isinstance(config, StrictProtocolConfig):
            raise TypeError("StrictProtocolConfig is required")
        self.config = config

    def discretize(self, decoded: DecodedAdjacencyBatch) -> GeneratedGraphBatch:
        if not isinstance(decoded, DecodedAdjacencyBatch):
            raise TypeError("DecodedAdjacencyBatch is required")
        probabilities = decoded.probabilities.detach().cpu()
        counts = decoded.node_counts.detach().cpu().clone()
        mask = decoded.node_mask.detach().cpu()
        if probabilities.ndim != 3 or probabilities.shape[1] != probabilities.shape[2]:
            raise StrictProtocolError("probabilities must be square batched matrices")
        batch, maximum, _ = probabilities.shape
        if mask.shape != (batch, maximum) or counts.shape != (batch,):
            raise StrictProtocolError("decoded masks and counts are inconsistent")
        if not torch.isfinite(probabilities).all():
            raise StrictProtocolError("probabilities must be finite")
        valid = mask.unsqueeze(-1) & mask.unsqueeze(-2)
        upper = torch.triu(torch.ones(maximum, maximum, dtype=torch.bool), diagonal=1).unsqueeze(0)
        selected = (probabilities >= self.config.threshold) & valid & upper
        adjacency = selected | selected.transpose(-1, -2)
        adjacency &= valid
        edge_indices: list[torch.LongTensor] = []
        for row in range(batch):
            endpoints = torch.nonzero(selected[row], as_tuple=False)
            edge_indices.append(
                endpoints.T.contiguous().to(torch.long)
                if endpoints.numel()
                else torch.empty((2, 0), dtype=torch.long)
            )
        return GeneratedGraphBatch(
            adjacency.to(torch.bool),
            counts,
            tuple(edge_indices),
            torch.arange(batch, dtype=torch.long),
            tuple(f"phase-c-strict:{row}" for row in range(batch)),
        )
