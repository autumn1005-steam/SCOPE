"""Source-train-only robust scaling for structural routing descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor

from topogenfound.data.partitions import EvaluationGraphView, TrainGraphView, require_train_view
from topogenfound.models.prototypes.records import canonical_json_sha256

from .descriptors import StructuralDescriptorBatch


@dataclass(frozen=True)
class _ScaleState:
    median: Tensor
    iqr: Tensor


class SourceStructuralScaler:
    """Median/IQR scaler whose fit capability is restricted to training views."""

    def __init__(self, eps: float = 1e-6) -> None:
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or float(eps) <= 0:
            raise ValueError("eps must be positive")
        self.eps = float(eps)
        self._states: dict[str, _ScaleState] = {}
        self.scaler_hash = ""

    @property
    def fitted(self) -> bool:
        return bool(self._states)

    def fit(
        self,
        view: TrainGraphView | EvaluationGraphView,
        descriptors: StructuralDescriptorBatch,
    ) -> "SourceStructuralScaler":
        checked = require_train_view(view)
        if descriptors.batch_size != len(checked.indices):
            raise ValueError("descriptor rows must match train view indices")
        states: dict[str, _ScaleState] = {}
        for name, values in (
            ("local", descriptors.local),
            ("meso", descriptors.meso),
            ("global", descriptors.global_),
        ):
            cpu = values.detach().cpu().double()
            median = torch.quantile(cpu, 0.5, dim=0)
            q25 = torch.quantile(cpu, 0.25, dim=0)
            q75 = torch.quantile(cpu, 0.75, dim=0)
            raw_iqr = q75 - q25

            # Some graph-structural descriptors are sparse by nature:
            # triangles, four-cycles, disconnected-component statistics, etc.
            # It is therefore common for at least 75% of the source graphs to
            # share the same value, producing IQR == 0 even though a minority
            # of graphs contain valid non-zero observations.
            #
            # Dividing those dimensions by eps (e.g. 1e-6) amplifies perfectly
            # normal descriptor values to 1e5--1e6 and makes the R1 factor MSE
            # dominate diffusion training.  Degenerate-IQR dimensions instead
            # keep their native descriptor scale via a unit denominator.
            safe_iqr = torch.where(
                raw_iqr > self.eps,
                raw_iqr,
                torch.ones_like(raw_iqr),
            )
            states[name] = _ScaleState(median, safe_iqr)
        self._states = states
        self.scaler_hash = canonical_json_sha256(self._canonical_payload())
        return self

    def _canonical_payload(self) -> dict[str, object]:
        if not self.fitted:
            raise RuntimeError("scaler has not been fitted")
        return {
            "eps": self.eps,
            "states": {
                name: {
                    "median": state.median.tolist(),
                    "iqr": state.iqr.tolist(),
                }
                for name, state in sorted(self._states.items())
            },
        }

    def transform(self, descriptors: StructuralDescriptorBatch) -> StructuralDescriptorBatch:
        if not self.fitted:
            raise RuntimeError("scaler has not been fitted")

        def apply(name: str, values: Tensor) -> Tensor:
            state = self._states[name]
            median = state.median.to(device=values.device, dtype=values.dtype)
            iqr = state.iqr.to(device=values.device, dtype=values.dtype)
            return (values - median) / iqr

        return StructuralDescriptorBatch(
            apply("local", descriptors.local),
            apply("meso", descriptors.meso),
            apply("global", descriptors.global_),
        )

    def state_dict(self) -> dict[str, object]:
        if not self.fitted:
            raise RuntimeError("scaler has not been fitted")
        return {
            "eps": self.eps,
            "states": {
                name: {"median": state.median.clone(), "iqr": state.iqr.clone()}
                for name, state in self._states.items()
            },
            "scaler_hash": self.scaler_hash,
        }

    @classmethod
    def from_state_dict(cls, payload: Mapping[str, object]) -> "SourceStructuralScaler":
        scaler = cls(float(payload["eps"]))
        raw_states = payload.get("states")
        if not isinstance(raw_states, Mapping) or set(raw_states) != {"local", "meso", "global"}:
            raise ValueError("scaler state must contain local/meso/global states")
        states: dict[str, _ScaleState] = {}
        for name in ("local", "meso", "global"):
            value = raw_states[name]
            if not isinstance(value, Mapping):
                raise ValueError("invalid scaler scale state")
            median = value["median"]
            iqr = value["iqr"]
            if not isinstance(median, Tensor) or not isinstance(iqr, Tensor) or median.shape != iqr.shape:
                raise ValueError("invalid scaler tensor state")
            states[name] = _ScaleState(median.detach().cpu().double().clone(), iqr.detach().cpu().double().clone())
        scaler._states = states
        scaler.scaler_hash = canonical_json_sha256(scaler._canonical_payload())
        expected_hash = payload.get("scaler_hash")
        if expected_hash is not None and expected_hash != scaler.scaler_hash:
            raise ValueError("scaler hash differs from scaler state")
        return scaler


__all__ = ["SourceStructuralScaler"]
