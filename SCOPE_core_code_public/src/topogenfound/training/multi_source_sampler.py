"""Exact resumable multi-source batch scheduling.

Source project: TEMPOFOUND.
Source path: audited multi-source batch scheduling concepts documented in
docs/CODEBASE_MAPPING.md.
Source snapshot: 1ABD250C4AD75E10B6990390FCC7E49452BC31FABF1226DEBF338481DF2A45B6.
Reuse status: reimplemented for finite static-graph batch sequences.
Modifications: uniform/target-weighted probabilities, isolated torch RNG,
per-source cursors/restarts, and complete JSON-safe continuation state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import torch


SamplingMode = Literal["uniform", "target_weighted"]


class MultiSourceBatchScheduler:
    """Choose sources probabilistically while cycling each finite sequence."""

    def __init__(
        self,
        sources: Mapping[str, Sequence[Any]],
        mode: SamplingMode = "uniform",
        weights: Mapping[str, float] | None = None,
        seed: int = 0,
    ) -> None:
        if not sources:
            raise ValueError("at least one source is required")
        if any(not name.strip() for name in sources):
            raise ValueError("source names must not be empty")
        if any(len(sequence) == 0 for sequence in sources.values()):
            raise ValueError("every source sequence must contain at least one batch")
        if mode not in {"uniform", "target_weighted"}:
            raise ValueError(f"unknown sampling mode: {mode!r}")
        self.mode = mode
        self.source_names = tuple(sources)
        self._sources = {name: sources[name] for name in self.source_names}
        if mode == "uniform":
            if weights is not None:
                raise ValueError("weights are only valid in target_weighted mode")
            raw_weights = {name: 1.0 for name in self.source_names}
        else:
            if weights is None or set(weights) != set(self.source_names):
                raise ValueError("weights must provide exactly one value per source")
            raw_weights = {name: float(weights[name]) for name in self.source_names}
            if any(weight < 0 or not math_isfinite(weight) for weight in raw_weights.values()):
                raise ValueError("source weights must be finite and nonnegative")
            if sum(raw_weights.values()) <= 0:
                raise ValueError("at least one source weight must be positive")
        total = sum(raw_weights.values())
        self.probabilities = {
            name: raw_weights[name] / total for name in self.source_names
        }
        self._probability_tensor = torch.tensor(
            [self.probabilities[name] for name in self.source_names], dtype=torch.float64
        )
        self._generator = torch.Generator().manual_seed(seed)
        self._cursors = {name: 0 for name in self.source_names}
        self.restart_counts = {name: 0 for name in self.source_names}
        self.batch_counts = {name: 0 for name in self.source_names}

    def next_batch(self) -> tuple[str, Any]:
        """Choose one source and return its next cyclic batch."""

        source_index = int(
            torch.multinomial(
                self._probability_tensor, 1, replacement=True, generator=self._generator
            ).item()
        )
        source = self.source_names[source_index]
        sequence = self._sources[source]
        cursor = self._cursors[source]
        batch = sequence[cursor]
        cursor += 1
        if cursor == len(sequence):
            cursor = 0
            self.restart_counts[source] += 1
        self._cursors[source] = cursor
        self.batch_counts[source] += 1
        return source, batch

    def state_dict(self) -> dict[str, object]:
        """Serialize RNG bytes, cursors, restart counts, and audit counters."""

        return {
            "mode": self.mode,
            "source_names": list(self.source_names),
            "probabilities": dict(self.probabilities),
            "cursors": dict(self._cursors),
            "restart_counts": dict(self.restart_counts),
            "batch_counts": dict(self.batch_counts),
            "generator_state": self._generator.get_state().tolist(),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore a scheduler only when source layout and probabilities match."""

        required = {
            "mode",
            "source_names",
            "probabilities",
            "cursors",
            "restart_counts",
            "batch_counts",
            "generator_state",
        }
        if set(state) != required:
            raise ValueError("scheduler state has missing or unexpected fields")
        if state["mode"] != self.mode or tuple(state["source_names"]) != self.source_names:
            raise ValueError("scheduler source layout differs from saved state")
        if state["probabilities"] != self.probabilities:
            raise ValueError("scheduler probabilities differ from saved state")
        cursors = dict(state["cursors"])
        restarts = dict(state["restart_counts"])
        counts = dict(state["batch_counts"])
        if set(cursors) != set(self.source_names) or set(restarts) != set(self.source_names) or set(counts) != set(self.source_names):
            raise ValueError("scheduler per-source state is incomplete")
        if any(not 0 <= int(cursors[name]) < len(self._sources[name]) for name in self.source_names):
            raise ValueError("saved source cursor is invalid")
        self._cursors = {name: int(cursors[name]) for name in self.source_names}
        self.restart_counts = {name: int(restarts[name]) for name in self.source_names}
        self.batch_counts = {name: int(counts[name]) for name in self.source_names}
        self._generator.set_state(torch.tensor(state["generator_state"], dtype=torch.uint8))


def math_isfinite(value: float) -> bool:
    """Avoid importing the full math namespace at scheduler call sites."""

    return value == value and value not in (float("inf"), float("-inf"))

