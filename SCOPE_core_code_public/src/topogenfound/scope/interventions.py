"""Deterministic paired interventions for SCOPE identifiability training.

The interventions are deliberately simple and train-only.  They never inspect
validation/test data and they reuse the caller's residual/noise pairing so the
measured response is attributable to one controlled factor at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .local_closure import DistributionalLocalClosureBatch, LocalClosureBatch


_DENSITY_STEP = 0.10
_DENSITY_FLOOR = 0.02
_DENSITY_CEILING = 0.95
_DEGREE_RAMP = (-0.04, -0.02, 0.0, 0.02, 0.04)
_RESIDUAL_SHIFT = 0.75
_LOCAL_CLOSURE_SHIFT = 0.75


@dataclass(frozen=True)
class SCOPEInterventionBatch:
    density_low: Tensor
    density_high: Tensor
    degree_changed: Tensor
    residual_changed: Tensor


def _validate(plan: Tensor, residual: Tensor) -> None:
    if not isinstance(plan, Tensor) or plan.ndim != 2 or plan.shape[1] != 21:
        raise ValueError("plan must have shape [B,21]")
    if not isinstance(residual, Tensor) or residual.ndim != 2 or residual.shape[1] != 8:
        raise ValueError("residual must have shape [B,8]")
    if plan.shape[0] != residual.shape[0]:
        raise ValueError("plan and residual must share a batch dimension")
    if not plan.is_floating_point() or not residual.is_floating_point():
        raise ValueError("plan and residual must be floating point")
    if plan.dtype != residual.dtype or plan.device != residual.device:
        raise ValueError("plan and residual must share dtype and device")
    if not torch.isfinite(plan).all() or not torch.isfinite(residual).all():
        raise ValueError("plan and residual must be finite")
    if torch.any(plan[:, 2:7][:, 1:] < plan[:, 2:7][:, :-1]):
        raise ValueError("degree quantiles must be monotone nondecreasing")



def build_local_closure_intervention(
    control: LocalClosureBatch,
    *,
    supported_mask: Tensor | None = None,
) -> LocalClosureBatch:
    """Increase one active degree-conditioned closure stratum per graph.

    The first active bucket is selected deterministically.  Both the stored
    residual and its already-rebased target are shifted in logit space, so the
    intervention changes local allocation while leaving the caller's plan,
    density and global-transitivity control untouched.
    """
    if control.residuals.shape[1] != 4:
        raise ValueError("local-closure controls must have four strata")
    if torch.any(~control.active_mask.any(dim=1)):
        raise ValueError("local-closure intervention requires an active stratum per row")
    if supported_mask is None:
        supported_mask = control.active_mask
    if supported_mask.shape != control.active_mask.shape or supported_mask.dtype is not torch.bool:
        raise ValueError("supported_mask must be boolean with shape [B,4]")
    residuals = control.residuals.clone()
    targets = control.target_clustering.clone()
    for row in range(residuals.shape[0]):
        active = torch.nonzero(
            control.active_mask[row] & supported_mask[row], as_tuple=False
        ).flatten()
        # With only one informative stratum there is no triangle-allocation
        # degree of freedom beyond global transitivity, so do not fabricate an
        # intervention that the decoder cannot identify.
        if active.numel() < 2:
            continue
        candidate_values = targets[row, active]
        headroom = 1.0 - candidate_values
        chosen = int(torch.argmax(headroom).item())
        if float(headroom[chosen]) <= 1e-4:
            continue
        bucket = int(active[chosen].item())
        residuals[row, bucket] = residuals[row, bucket] + _LOCAL_CLOSURE_SHIFT
        value = targets[row, bucket].clamp(1e-5, 1.0 - 1e-5)
        targets[row, bucket] = torch.sigmoid(torch.logit(value) + _LOCAL_CLOSURE_SHIFT)
    return LocalClosureBatch(
        residuals=residuals,
        active_mask=control.active_mask.clone(),
        target_clustering=targets,
    )


def build_distributional_local_closure_intervention(
    control: DistributionalLocalClosureBatch,
    *,
    supported_mask: Tensor | None = None,
) -> DistributionalLocalClosureBatch:
    if control.target_histogram.shape[1:] != (4, 8):
        raise ValueError("distributional local-closure controls must have shape [B,4,8]")
    # A row may legitimately have no informative local-closure
    # stratum, for example when the graph has no supported wedge
    # structure.  Such a row has no identifiable distributional
    # local-closure intervention and is therefore a no-op.  The
    # row-wise loop below already implements that contract by
    # continuing when the active/supported intersection is empty.
    if supported_mask is None:
        supported_mask = control.active_mask
    if supported_mask.shape != control.active_mask.shape or supported_mask.dtype is not torch.bool:
        raise ValueError("supported_mask must be boolean with shape [B,4]")
    targets = control.target_histogram.clone()
    for row in range(targets.shape[0]):
        active = torch.nonzero(
            control.active_mask[row] & supported_mask[row], as_tuple=False
        ).flatten()
        if active.numel() == 0:
            continue
        # Select the stratum with the most concentrated mass: it gives the
        # intervention a clear, deterministic CDF direction.
        concentration = targets[row, active].max(dim=1).values
        bucket = int(active[int(torch.argmax(concentration).item())].item())
        source_bin = int(torch.argmax(targets[row, bucket]).item())
        destination = source_bin + 1 if source_bin < 7 else source_bin - 1
        available = targets[row, bucket, source_bin]
        shift = torch.minimum(available * 0.25, available.new_tensor(0.10))
        if float(shift) <= 1e-8:
            continue
        targets[row, bucket, source_bin] = targets[row, bucket, source_bin] - shift
        targets[row, bucket, destination] = targets[row, bucket, destination] + shift
    return DistributionalLocalClosureBatch(
        target_histogram=targets,
        active_mask=control.active_mask.clone(),
    )

def build_training_interventions(
    plan: Tensor,
    residual: Tensor,
) -> SCOPEInterventionBatch:
    """Construct paired density, degree-shape, and residual interventions.

    Density endpoints are always ordered and remain inside the valid unit
    interval.  The degree intervention adds a zero-centered increasing ramp to
    the residual-degree quantiles, so monotonicity is preserved even when the
    original quantiles contain ties.  The residual intervention touches only
    coordinate zero.
    """

    _validate(plan, residual)

    density = plan[:, 1].clamp(_DENSITY_FLOOR, _DENSITY_CEILING)
    low_density = (density - _DENSITY_STEP).clamp(
        min=_DENSITY_FLOOR, max=_DENSITY_CEILING - _DENSITY_STEP
    )
    high_density = (density + _DENSITY_STEP).clamp(
        min=_DENSITY_FLOOR + _DENSITY_STEP, max=_DENSITY_CEILING
    )
    # The two clamped branches above guarantee a positive gap, but keep this
    # explicit fail-closed check because the intervention is part of evidence.
    if not torch.all(high_density > low_density):
        raise ValueError("density intervention endpoints must be strictly ordered")

    density_low = plan.clone()
    density_high = plan.clone()
    density_low[:, 1] = low_density
    density_high[:, 1] = high_density

    degree_changed = plan.clone()
    ramp = plan.new_tensor(_DEGREE_RAMP)[None, :]
    degree_changed[:, 2:7] = plan[:, 2:7] + ramp
    if torch.any(degree_changed[:, 2:7][:, 1:] < degree_changed[:, 2:7][:, :-1]):
        raise RuntimeError("degree intervention unexpectedly broke monotonicity")

    residual_changed = residual.clone()
    residual_changed[:, 0] = residual_changed[:, 0] + _RESIDUAL_SHIFT

    return SCOPEInterventionBatch(
        density_low=density_low,
        density_high=density_high,
        degree_changed=degree_changed,
        residual_changed=residual_changed,
    )


__all__ = [
    "SCOPEInterventionBatch",
    "build_training_interventions",
    "build_local_closure_intervention",
    "build_distributional_local_closure_intervention",
]
