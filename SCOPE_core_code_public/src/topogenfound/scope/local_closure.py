"""Degree-conditioned local-closure controls for SCOPE-v2.4.

The control is intentionally separate from TopologyPlanV4.  It represents how
node-local triangle closure is allocated across four fixed, permutation-
invariant degree strata, relative to a graph-level transitivity baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Sequence

import torch
from torch import Tensor


LOCAL_CLOSURE_VERSION = "scope-v2.4-dclr-local-closure-v1"
DISTRIBUTIONAL_LOCAL_CLOSURE_VERSION = "scope-v2.4.2-distributional-dclr-v1"
_NUM_STRATA = 4
_NUM_DISTRIBUTIONAL_BINS = 8
_LOGIT_EPS = 1e-5
DISTRIBUTIONAL_CLOSURE_BIN_EDGES = (0.0, 1e-8, 0.05, 0.20, 0.35, 0.50, 0.70, 0.90, 1.000001)
_DISTRIBUTIONAL_EDGES = DISTRIBUTIONAL_CLOSURE_BIN_EDGES


def _canonical_hash(version: str, residuals: Tensor, active_mask: Tensor) -> str:
    payload = {
        "version": version,
        "residuals": [float(value) for value in residuals.detach().to(torch.float64).cpu().tolist()],
        "active_mask": [bool(value) for value in active_mask.detach().cpu().tolist()],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def _clamped_logit(value: Tensor) -> Tensor:
    return torch.logit(value.clamp(_LOGIT_EPS, 1.0 - _LOGIT_EPS))




def _distributional_centers(*, dtype: torch.dtype, device: torch.device) -> Tensor:
    edges = torch.tensor(_DISTRIBUTIONAL_EDGES, dtype=dtype, device=device)
    centers = 0.5 * (edges[:-1] + edges[1:])
    centers[0] = 0.0
    return centers


def _canonical_distributional_hash(version: str, histogram: Tensor, active_mask: Tensor) -> str:
    payload = {
        "version": version,
        "histogram": [
            [float(value) for value in row]
            for row in histogram.detach().to(torch.float64).cpu().tolist()
        ],
        "active_mask": [bool(value) for value in active_mask.detach().cpu().tolist()],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


@dataclass(frozen=True)
class DistributionalLocalClosureControl:
    histogram: Tensor
    active_mask: Tensor
    version: str = DISTRIBUTIONAL_LOCAL_CLOSURE_VERSION

    def __post_init__(self) -> None:
        if self.histogram.shape != (_NUM_STRATA, _NUM_DISTRIBUTIONAL_BINS) or not self.histogram.is_floating_point():
            raise ValueError("distributional local-closure histogram must be floating point with shape [4,8]")
        if self.active_mask.shape != (_NUM_STRATA,) or self.active_mask.dtype is not torch.bool:
            raise ValueError("distributional local-closure active_mask must be boolean with shape [4]")
        if not torch.isfinite(self.histogram).all() or torch.any(self.histogram < 0.0):
            raise ValueError("distributional local-closure histogram must be finite and nonnegative")
        for bucket in range(_NUM_STRATA):
            total = self.histogram[bucket].sum()
            if bool(self.active_mask[bucket]):
                if not torch.allclose(total, total.new_tensor(1.0), atol=1e-6, rtol=0.0):
                    raise ValueError("active distributional histogram rows must sum to one")
            elif float(total) != 0.0:
                raise ValueError("inactive distributional histogram rows must be zero")
        if self.version != DISTRIBUTIONAL_LOCAL_CLOSURE_VERSION:
            raise ValueError("unsupported distributional local-closure control version")

    @property
    def canonical_hash(self) -> str:
        return _canonical_distributional_hash(self.version, self.histogram, self.active_mask)


@dataclass(frozen=True)
class DistributionalLocalClosureBatch:
    target_histogram: Tensor
    active_mask: Tensor

    def __post_init__(self) -> None:
        if self.target_histogram.ndim != 3 or self.target_histogram.shape[1:] != (_NUM_STRATA, _NUM_DISTRIBUTIONAL_BINS):
            raise ValueError("batched distributional local-closure histogram must have shape [B,4,8]")
        if self.active_mask.shape != self.target_histogram.shape[:2] or self.active_mask.dtype is not torch.bool:
            raise ValueError("batched distributional local-closure active_mask must be boolean with shape [B,4]")
        if not torch.isfinite(self.target_histogram).all() or torch.any(self.target_histogram < 0.0):
            raise ValueError("batched distributional local-closure histogram must be finite and nonnegative")

@dataclass(frozen=True)
class LocalClosureControl:
    residuals: Tensor
    active_mask: Tensor
    version: str = LOCAL_CLOSURE_VERSION

    def __post_init__(self) -> None:
        if self.residuals.shape != (_NUM_STRATA,) or not self.residuals.is_floating_point():
            raise ValueError("local-closure residuals must be floating point with shape [4]")
        if self.active_mask.shape != (_NUM_STRATA,) or self.active_mask.dtype is not torch.bool:
            raise ValueError("local-closure active_mask must be boolean with shape [4]")
        if not torch.isfinite(self.residuals).all():
            raise ValueError("local-closure residuals must be finite")
        if self.version != LOCAL_CLOSURE_VERSION:
            raise ValueError("unsupported local-closure control version")

    @property
    def canonical_hash(self) -> str:
        return _canonical_hash(self.version, self.residuals, self.active_mask)


@dataclass(frozen=True)
class LocalClosureBatch:
    residuals: Tensor
    active_mask: Tensor
    target_clustering: Tensor

    def __post_init__(self) -> None:
        if self.residuals.ndim != 2 or self.residuals.shape[1] != _NUM_STRATA:
            raise ValueError("batched local-closure residuals must have shape [B,4]")
        if self.active_mask.shape != self.residuals.shape or self.active_mask.dtype is not torch.bool:
            raise ValueError("batched local-closure active_mask must be boolean with shape [B,4]")
        if self.target_clustering.shape != self.residuals.shape:
            raise ValueError("batched local-closure targets must have shape [B,4]")
        if not torch.isfinite(self.residuals).all() or not torch.isfinite(self.target_clustering).all():
            raise ValueError("batched local-closure values must be finite")
        if torch.any((self.target_clustering < 0.0) | (self.target_clustering > 1.0)):
            raise ValueError("local-clustering targets must lie in [0,1]")


def degree_strata(degrees: Tensor) -> tuple[Tensor, Tensor]:
    """Return fixed log-degree bucket ids and which of the four buckets occur.

    Degree < 2 is non-informative for local clustering and receives bucket -1.
    """
    if degrees.ndim != 1 or not degrees.is_floating_point():
        raise ValueError("degrees must be a floating point vector")
    if not torch.isfinite(degrees).all() or torch.any(degrees < 0.0):
        raise ValueError("degrees must be finite and nonnegative")
    bucket_ids = torch.full(degrees.shape, -1, dtype=torch.long, device=degrees.device)
    eligible = degrees >= 2.0
    active = torch.zeros(_NUM_STRATA, dtype=torch.bool, device=degrees.device)
    if not bool(eligible.any()):
        return bucket_ids, active
    d_max = degrees.max().clamp_min(2.0)
    denominator = torch.log1p(d_max)
    normalized = torch.log1p(degrees[eligible]) / denominator
    buckets = torch.floor(normalized * float(_NUM_STRATA)).to(torch.long).clamp(0, _NUM_STRATA - 1)
    bucket_ids[eligible] = buckets
    active.scatter_(0, torch.unique(buckets), True)
    return bucket_ids, active


def degree_conditioned_clustering(
    clustering: Tensor,
    degrees: Tensor,
    node_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    if clustering.ndim != 1 or degrees.shape != clustering.shape:
        raise ValueError("clustering and degrees must be vectors of equal shape")
    if node_mask.shape != clustering.shape or node_mask.dtype is not torch.bool:
        raise ValueError("node_mask must be boolean and match clustering")
    bucket_ids, _ = degree_strata(torch.where(node_mask, degrees, torch.zeros_like(degrees)))
    profile = clustering.new_zeros((_NUM_STRATA,))
    active = torch.zeros(_NUM_STRATA, dtype=torch.bool, device=clustering.device)
    for bucket in range(_NUM_STRATA):
        members = node_mask & (bucket_ids == bucket)
        if bool(members.any()):
            profile[bucket] = clustering[members].mean()
            active[bucket] = True
    return profile, active


def soft_local_clustering(probabilities: Tensor, node_mask: Tensor, *, degrees: Tensor | None = None) -> Tensor:
    """Differentiable weighted local clustering for a symmetric probability matrix."""
    if probabilities.ndim != 3 or probabilities.shape[1] != probabilities.shape[2]:
        raise ValueError("probabilities must have shape [B,N,N]")
    if node_mask.shape != probabilities.shape[:2] or node_mask.dtype is not torch.bool:
        raise ValueError("node_mask must be boolean with shape [B,N]")
    pair_mask = node_mask[:, :, None] & node_mask[:, None, :]
    p = probabilities * pair_mask.to(probabilities.dtype)
    diagonal = torch.eye(p.shape[1], dtype=torch.bool, device=p.device)[None]
    p = p.masked_fill(diagonal, 0.0)
    expected_degrees = p.sum(dim=-1)
    if degrees is None:
        denominator_degrees = expected_degrees
    else:
        if degrees.shape != expected_degrees.shape or not degrees.is_floating_point():
            raise ValueError("degrees must be floating point with shape [B,N]")
        if degrees.device != p.device or degrees.dtype != p.dtype:
            raise ValueError("degrees must share probability dtype/device")
        denominator_degrees = degrees
    common = p @ p
    triangle_participation = 0.5 * (common * p).sum(dim=-1)
    denominator = denominator_degrees * (denominator_degrees - 1.0)
    clustering = torch.where(
        denominator_degrees >= 2.0,
        2.0 * triangle_participation / denominator.clamp_min(torch.finfo(p.dtype).eps),
        torch.zeros_like(denominator_degrees),
    )
    return clustering * node_mask.to(clustering.dtype)


def _hard_transitivity(adjacency: Tensor) -> Tensor:
    degrees = adjacency.sum(dim=-1)
    wedges = 0.5 * torch.sum(degrees * (degrees - 1.0))
    triangles = torch.trace(adjacency @ adjacency @ adjacency) / 6.0
    if float(wedges.detach()) <= 0.0:
        return adjacency.new_zeros(())
    return (3.0 * triangles / wedges).clamp(0.0, 1.0)



def supported_degree_strata(target_degrees: Tensor, node_mask: Tensor) -> Tensor:
    if target_degrees.ndim != 2 or node_mask.shape != target_degrees.shape:
        raise ValueError("target_degrees and node_mask must have shape [B,N]")
    if node_mask.dtype is not torch.bool:
        raise ValueError("node_mask must be boolean")
    rows: list[Tensor] = []
    for row in range(target_degrees.shape[0]):
        count = int(node_mask[row].sum().item())
        _, active = degree_strata(target_degrees[row, :count].detach())
        rows.append(active)
    return torch.stack(rows)

def local_closure_control_from_adjacency(adjacency: Tensor) -> LocalClosureControl:
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square")
    if not adjacency.is_floating_point():
        adjacency = adjacency.to(torch.float32)
    if not torch.isfinite(adjacency).all():
        raise ValueError("adjacency must be finite")
    if not torch.allclose(adjacency, adjacency.T, atol=1e-6, rtol=0.0):
        raise ValueError("adjacency must be symmetric")
    n = adjacency.shape[0]
    node_mask = torch.ones(n, dtype=torch.bool, device=adjacency.device)
    degrees = adjacency.sum(dim=-1)
    clustering = soft_local_clustering(adjacency.unsqueeze(0), node_mask.unsqueeze(0))[0]
    profile, active = degree_conditioned_clustering(clustering, degrees, node_mask)
    transitivity = _hard_transitivity(adjacency)
    residuals = _clamped_logit(profile) - _clamped_logit(transitivity).expand_as(profile)
    residuals = torch.where(active, residuals, torch.zeros_like(residuals))
    return LocalClosureControl(residuals=residuals.detach(), active_mask=active.detach())


def batch_local_closure_controls(
    controls: Sequence[LocalClosureControl],
    *,
    target_transitivity: Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> LocalClosureBatch:
    if not controls:
        raise ValueError("at least one local-closure control is required")
    if target_transitivity.ndim == 2 and target_transitivity.shape[1] == 1:
        target_transitivity = target_transitivity[:, 0]
    if target_transitivity.shape != (len(controls),):
        raise ValueError("target_transitivity must have shape [B] or [B,1]")
    residuals = torch.stack([item.residuals for item in controls]).to(device=device, dtype=dtype)
    active_mask = torch.stack([item.active_mask for item in controls]).to(device=device)
    baseline = _clamped_logit(target_transitivity.to(device=device, dtype=dtype)).unsqueeze(1)
    targets = torch.sigmoid(baseline + residuals)
    targets = torch.where(active_mask, targets, torch.zeros_like(targets))
    return LocalClosureBatch(residuals=residuals, active_mask=active_mask, target_clustering=targets)


def degree_conditioned_clustering_histogram(
    clustering: Tensor,
    degrees: Tensor,
    node_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    if clustering.ndim != 1 or degrees.shape != clustering.shape:
        raise ValueError("clustering and degrees must be vectors of equal shape")
    if node_mask.shape != clustering.shape or node_mask.dtype is not torch.bool:
        raise ValueError("node_mask must be boolean and match clustering")
    bucket_ids, _ = degree_strata(torch.where(node_mask, degrees, torch.zeros_like(degrees)))
    histogram = clustering.new_zeros((_NUM_STRATA, _NUM_DISTRIBUTIONAL_BINS))
    active = torch.zeros(_NUM_STRATA, dtype=torch.bool, device=clustering.device)
    edges = torch.tensor(_DISTRIBUTIONAL_EDGES, dtype=clustering.dtype, device=clustering.device)
    for bucket in range(_NUM_STRATA):
        members = node_mask & (bucket_ids == bucket)
        if not bool(members.any()):
            continue
        values = clustering[members].clamp(0.0, 1.0)
        bins = torch.bucketize(values, edges[1:-1], right=False)
        counts = torch.bincount(bins, minlength=_NUM_DISTRIBUTIONAL_BINS).to(clustering.dtype)
        histogram[bucket] = counts / counts.sum().clamp_min(1.0)
        active[bucket] = True
    return histogram, active


def soft_degree_conditioned_clustering_histogram(
    clustering: Tensor,
    degrees: Tensor,
    node_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    if clustering.ndim != 1 or degrees.shape != clustering.shape:
        raise ValueError("clustering and degrees must be vectors of equal shape")
    if node_mask.shape != clustering.shape or node_mask.dtype is not torch.bool:
        raise ValueError("node_mask must be boolean and match clustering")
    bucket_ids, _ = degree_strata(torch.where(node_mask, degrees.detach(), torch.zeros_like(degrees.detach())))
    histogram = clustering.new_zeros((_NUM_STRATA, _NUM_DISTRIBUTIONAL_BINS))
    active = torch.zeros(_NUM_STRATA, dtype=torch.bool, device=clustering.device)
    centers = _distributional_centers(dtype=clustering.dtype, device=clustering.device)
    gaps = torch.diff(centers)
    scales = torch.empty_like(centers)
    scales[0] = gaps[0]
    scales[-1] = gaps[-1]
    scales[1:-1] = torch.minimum(gaps[:-1], gaps[1:])
    scales = scales.clamp_min(clustering.new_tensor(0.025))
    for bucket in range(_NUM_STRATA):
        members = node_mask & (bucket_ids == bucket)
        if not bool(members.any()):
            continue
        values = clustering[members].clamp(0.0, 1.0)[:, None]
        logits = -((values - centers[None, :]) / scales[None, :]).square()
        membership = torch.softmax(logits, dim=-1)
        histogram[bucket] = membership.mean(dim=0)
        active[bucket] = True
    return histogram, active


def cdf_distance(left: Tensor, right: Tensor, active_mask: Tensor) -> Tensor:
    if left.shape != right.shape or left.shape[-2:] != (_NUM_STRATA, _NUM_DISTRIBUTIONAL_BINS):
        raise ValueError("distributional histograms must end with shape [4,8]")
    if active_mask.shape != left.shape[:-1] or active_mask.dtype is not torch.bool:
        raise ValueError("distributional active_mask must match histogram strata")
    left_cdf = torch.cumsum(left, dim=-1)[..., :-1]
    right_cdf = torch.cumsum(right, dim=-1)[..., :-1]
    centers = _distributional_centers(dtype=left.dtype, device=left.device)
    gaps = torch.diff(centers)
    per_stratum = torch.sum(torch.abs(left_cdf - right_cdf) * gaps, dim=-1)
    if not bool(active_mask.any()):
        return left.sum() * 0.0
    return per_stratum[active_mask].mean()


def distributional_local_closure_control_from_adjacency(
    adjacency: Tensor,
) -> DistributionalLocalClosureControl:
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square")
    if not adjacency.is_floating_point():
        adjacency = adjacency.to(torch.float32)
    if not torch.isfinite(adjacency).all():
        raise ValueError("adjacency must be finite")
    if not torch.allclose(adjacency, adjacency.T, atol=1e-6, rtol=0.0):
        raise ValueError("adjacency must be symmetric")
    n = adjacency.shape[0]
    node_mask = torch.ones(n, dtype=torch.bool, device=adjacency.device)
    degrees = adjacency.sum(dim=-1)
    clustering = soft_local_clustering(adjacency.unsqueeze(0), node_mask.unsqueeze(0))[0]
    histogram, active = degree_conditioned_clustering_histogram(clustering, degrees, node_mask)
    return DistributionalLocalClosureControl(
        histogram=histogram.detach(), active_mask=active.detach()
    )


def batch_distributional_local_closure_controls(
    controls: Sequence[DistributionalLocalClosureControl],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> DistributionalLocalClosureBatch:
    if not controls:
        raise ValueError("at least one distributional local-closure control is required")
    histogram = torch.stack([item.histogram for item in controls]).to(device=device, dtype=dtype)
    active_mask = torch.stack([item.active_mask for item in controls]).to(device=device)
    return DistributionalLocalClosureBatch(
        target_histogram=histogram, active_mask=active_mask
    )
