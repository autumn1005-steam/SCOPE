"""Frozen Stage-I dynamic-decoder inference for accepted B2B latents."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from topogenfound.generation.evidence import (
    ValidatedGenerationEvidence,
    instantiate_frozen_decoder,
)


class PhaseCDecodeError(RuntimeError):
    """Raised when latent decoding violates the Phase C contract."""


@dataclass(frozen=True)
class DecodedAdjacencyBatch:
    logits: torch.Tensor
    probabilities: torch.Tensor
    node_mask: torch.BoolTensor
    node_counts: torch.LongTensor


class FrozenDynamicDecoderBridge:
    """Decode full tangent latents without optimization or discretization."""

    def __init__(self, evidence: ValidatedGenerationEvidence) -> None:
        self._evidence = evidence
        self._decoder = instantiate_frozen_decoder(evidence)

    @classmethod
    def from_evidence(cls, evidence: ValidatedGenerationEvidence) -> "FrozenDynamicDecoderBridge":
        if not isinstance(evidence, ValidatedGenerationEvidence):
            raise TypeError("ValidatedGenerationEvidence is required")
        return cls(evidence)

    def decode(self, node_counts: torch.LongTensor) -> DecodedAdjacencyBatch:
        """Return finite CPU logits and probabilities, without graph creation."""

        try:
            if not isinstance(node_counts, torch.Tensor) or node_counts.dtype != torch.long or node_counts.ndim != 1:
                raise PhaseCDecodeError("node_counts must be a rank-one LongTensor")
            latents = self._evidence.full_tangent_latents.detach().cpu().to(torch.float32)
            counts = node_counts.detach().cpu().clone()
            if counts.shape[0] != latents.shape[0]:
                raise PhaseCDecodeError("node-count and latent rows differ")
            maximum = self._evidence.decoder_spec.max_nodes
            if torch.any(counts < 2) or torch.any(counts > maximum):
                raise PhaseCDecodeError("requested size is outside the accepted decoder bound")
            mask = torch.arange(maximum).unsqueeze(0) < counts.unsqueeze(1)
            target = self._evidence.target_embedding.detach().cpu().to(torch.float32)
            target = target.unsqueeze(0).expand(latents.shape[0], -1)
            with torch.inference_mode():
                logits = self._decoder(latents, counts, mask, target, None).detach().cpu().to(torch.float32)
                probabilities = torch.sigmoid(logits).detach().cpu().to(torch.float32)
            expected_shape = (latents.shape[0], maximum, maximum)
            if logits.shape != expected_shape or probabilities.shape != expected_shape:
                raise PhaseCDecodeError("decoder returned an unexpected shape")
            if not torch.isfinite(logits).all() or not torch.isfinite(probabilities).all():
                raise PhaseCDecodeError("decoder returned non-finite values")
            if not torch.equal(logits, logits.transpose(-1, -2)):
                raise PhaseCDecodeError("decoder logits are not symmetric")
            invalid = ~(mask.unsqueeze(-1) & mask.unsqueeze(-2))
            diagonal = torch.eye(maximum, dtype=torch.bool).unsqueeze(0)
            non_edge = invalid | diagonal
            if not torch.all(logits.masked_select(non_edge) == self._decoder.mask_fill_value):
                raise PhaseCDecodeError("decoder non-edge convention is invalid")
            return DecodedAdjacencyBatch(logits, probabilities, mask, counts)
        except PhaseCDecodeError:
            raise
        except Exception as error:
            raise PhaseCDecodeError("frozen dynamic decoding failed") from error
