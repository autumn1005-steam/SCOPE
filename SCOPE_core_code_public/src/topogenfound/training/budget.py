"""Optimizer-step-authoritative training budgets.

Source project: TEMPOFOUND.
Source path: audited fixed-update budget logic documented in
docs/CODEBASE_MAPPING.md.
Source snapshot: 1ABD250C4AD75E10B6990390FCC7E49452BC31FABF1226DEBF338481DF2A45B6.
Reuse status: reimplemented for static graph mini-batches.
Modifications: exact gradient-accumulation accounting, resumable immutable
state, overrun prevention, and JSON/CSV budget audits.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class BudgetState:
    """Serializable progress under a fixed optimizer-step budget."""

    total_optimizer_steps: int
    accumulation_steps: int
    optimizer_steps_completed: int
    micro_batches_completed: int


class BudgetController:
    """Convert a fixed optimizer-step budget into exact micro-batch boundaries."""

    def __init__(self, total_optimizer_steps: int, accumulation_steps: int = 1) -> None:
        for name, value in {
            "total_optimizer_steps": total_optimizer_steps,
            "accumulation_steps": accumulation_steps,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.total_optimizer_steps = total_optimizer_steps
        self.accumulation_steps = accumulation_steps
        self._optimizer_steps_completed = 0
        self._micro_batches_completed = 0

    @property
    def state(self) -> BudgetState:
        """Return an immutable snapshot of current progress."""

        return BudgetState(
            self.total_optimizer_steps,
            self.accumulation_steps,
            self._optimizer_steps_completed,
            self._micro_batches_completed,
        )

    @property
    def should_continue(self) -> bool:
        """Whether another micro-batch is permitted by the budget."""

        return self._optimizer_steps_completed < self.total_optimizer_steps

    def record_micro_batch(self) -> bool:
        """Record one micro-batch and return whether optimizer.step is due."""

        if not self.should_continue:
            raise RuntimeError("optimizer-step budget is exhausted")
        self._micro_batches_completed += 1
        optimizer_step_due = self._micro_batches_completed % self.accumulation_steps == 0
        if optimizer_step_due:
            self._optimizer_steps_completed += 1
        return optimizer_step_due

    def state_dict(self) -> dict[str, int]:
        """Return a plain serializable state dictionary."""

        return asdict(self.state)

    def load_state_dict(self, state: Mapping[str, int]) -> None:
        """Restore progress after validating configuration and boundaries."""

        required = set(BudgetState.__dataclass_fields__)
        if set(state) != required:
            raise ValueError("budget state has missing or unexpected fields")
        if state["total_optimizer_steps"] != self.total_optimizer_steps:
            raise ValueError("total_optimizer_steps differs from saved state")
        if state["accumulation_steps"] != self.accumulation_steps:
            raise ValueError("accumulation_steps differs from saved state")
        micro_batches = state["micro_batches_completed"]
        optimizer_steps = state["optimizer_steps_completed"]
        if not 0 <= micro_batches <= self.total_optimizer_steps * self.accumulation_steps:
            raise ValueError("saved micro-batch progress is outside the budget")
        if optimizer_steps != micro_batches // self.accumulation_steps:
            raise ValueError("saved optimizer/micro-batch progress is inconsistent")
        self._micro_batches_completed = micro_batches
        self._optimizer_steps_completed = optimizer_steps

    def _audit_payload(
        self, source_batch_counts: Mapping[str, int] | None
    ) -> dict[str, object]:
        payload: dict[str, object] = self.state_dict()
        payload["expected_micro_batches"] = (
            self.total_optimizer_steps * self.accumulation_steps
        )
        payload["source_batch_counts"] = dict(source_batch_counts or {})
        return payload

    def write_audit_json(
        self, path: Path, source_batch_counts: Mapping[str, int] | None = None
    ) -> None:
        """Write one complete budget audit as JSON."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self._audit_payload(source_batch_counts), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )

    def write_audit_csv(
        self, path: Path, source_batch_counts: Mapping[str, int] | None = None
    ) -> None:
        """Write per-source rows with repeated fixed-budget totals."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        counts = dict(source_batch_counts or {"": 0})
        fieldnames = [
            "source",
            "source_micro_batches",
            "total_optimizer_steps",
            "accumulation_steps",
            "optimizer_steps_completed",
            "micro_batches_completed",
            "expected_micro_batches",
        ]
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for source, count in sorted(counts.items()):
                writer.writerow(
                    {
                        "source": source,
                        "source_micro_batches": count,
                        **self.state_dict(),
                        "expected_micro_batches": self.total_optimizer_steps
                        * self.accumulation_steps,
                    }
                )

