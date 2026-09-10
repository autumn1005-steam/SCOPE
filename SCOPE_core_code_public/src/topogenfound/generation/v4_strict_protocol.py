"""V4 Gate C strict discretization and frozen evaluation-support contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Iterable, Literal

import torch


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ACCEPTED_SUPPORT_SOURCE = "accepted_phase_a_protocol"
_ACCEPTED_SUPPORT_PROTOCOL = "phase-a-global-node-support"


@dataclass(frozen=True)
class FrozenEvaluationSupport:
    """Content-addressed histogram support fixed before any Gate C run."""

    evaluation_degree_width: int
    artifact_sha256: str
    source: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.evaluation_degree_width, bool)
            or not isinstance(self.evaluation_degree_width, int)
            or self.evaluation_degree_width < 2
        ):
            raise ValueError("evaluation_degree_width must be an integer >= 2")
        if not _SHA256.fullmatch(self.artifact_sha256):
            raise ValueError("artifact_sha256 must be lowercase SHA-256")
        if self.source != _ACCEPTED_SUPPORT_SOURCE:
            raise ValueError("support must come from a frozen accepted protocol")


def load_frozen_evaluation_support(path: Path) -> FrozenEvaluationSupport:
    """Load width only from an accepted, content-addressed protocol artifact."""

    artifact = Path(path)
    raw = artifact.read_bytes()
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("evaluation support artifact must be valid JSON") from error
    if not isinstance(payload, dict):
        raise ValueError("evaluation support artifact must be a JSON object")
    if payload.get("status") != "accepted":
        raise ValueError("evaluation support artifact is not accepted")
    if payload.get("protocol") != _ACCEPTED_SUPPORT_PROTOCOL:
        raise ValueError("evaluation support protocol identity mismatch")
    if payload.get("source") != _ACCEPTED_SUPPORT_SOURCE:
        raise ValueError("support must come from a frozen accepted protocol")
    return FrozenEvaluationSupport(
        evaluation_degree_width=payload.get("evaluation_degree_width"),
        artifact_sha256=sha256(raw).hexdigest(),
        source=payload["source"],
    )


@dataclass(frozen=True)
class V4StrictProtocol:
    """Closed Gate C protocol; every enhanced operation is represented and false."""

    support: FrozenEvaluationSupport
    protocol: Literal["v4_gate_c_strict"] = "v4_gate_c_strict"
    threshold: float = 0.5
    bernoulli_sampling: bool = False
    logit_shift: bool = False
    top_e: bool = False
    spanning_forest: bool = False
    component_projection: bool = False
    connectivity_repair: bool = False
    post_sampling_mutation: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.support, FrozenEvaluationSupport):
            raise TypeError("FrozenEvaluationSupport is required")
        if self.protocol != "v4_gate_c_strict" or self.threshold != 0.5:
            raise ValueError("V4 Gate C is strict sigmoid threshold 0.5")
        forbidden = (
            self.bernoulli_sampling,
            self.logit_shift,
            self.top_e,
            self.spanning_forest,
            self.component_projection,
            self.connectivity_repair,
            self.post_sampling_mutation,
        )
        if any(forbidden):
            raise ValueError("enhanced operation is forbidden in strict Gate C")

    @property
    def evaluation_degree_width(self) -> int:
        return self.support.evaluation_degree_width

    @property
    def config_hash(self) -> str:
        encoded = json.dumps(
            asdict(self),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return sha256(encoded).hexdigest()


def discretize_strict_logits(
    logits: torch.Tensor,
    node_mask: torch.Tensor,
    config: V4StrictProtocol,
) -> torch.BoolTensor:
    """Apply exactly sigmoid(logits) >= 0.5 on valid upper-triangle pairs."""

    if not isinstance(config, V4StrictProtocol):
        raise TypeError("V4StrictProtocol is required")
    if logits.ndim != 3 or logits.shape[1] != logits.shape[2]:
        raise ValueError("logits must have shape [B,N,N]")
    batch_size, max_nodes, _ = logits.shape
    if node_mask.shape != (batch_size, max_nodes) or node_mask.dtype != torch.bool:
        raise ValueError("node_mask must be boolean with shape [B,N]")
    if not torch.isfinite(logits).all():
        raise ValueError("logits must be finite")
    valid = node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)
    upper = torch.triu(
        torch.ones(
            (max_nodes, max_nodes),
            dtype=torch.bool,
            device=logits.device,
        ),
        diagonal=1,
    ).unsqueeze(0)
    selected = (torch.sigmoid(logits) >= config.threshold) & valid & upper
    adjacency = selected | selected.transpose(-1, -2)
    return adjacency.to(torch.bool)


def validate_degree_support(
    degrees: Iterable[int],
    support: FrozenEvaluationSupport,
) -> None:
    """Reject dynamic widening and any legal degree outside frozen support."""

    if not isinstance(support, FrozenEvaluationSupport):
        raise TypeError("FrozenEvaluationSupport is required")
    for degree in degrees:
        if isinstance(degree, bool) or not isinstance(degree, int) or degree < 0:
            raise ValueError("degrees must be nonnegative integers")
        if degree >= support.evaluation_degree_width:
            raise ValueError(
                f"observed legal degree {degree} exceeds frozen "
                f"evaluation_degree_width {support.evaluation_degree_width}"
            )
