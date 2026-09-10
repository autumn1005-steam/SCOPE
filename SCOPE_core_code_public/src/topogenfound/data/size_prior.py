"""Train-only target graph node-count priors.

Source projects: TopSHD graph-size handling and TEMPOFOUND target-training-only
selection discipline.
Source paths: audited concepts in docs/CODEBASE_MAPPING.md and
docs/ARCHITECTURE_DESIGN.md.
Source snapshots: TEMPOFOUND 1ABD250C4AD75E10B6990390FCC7E49452BC31FABF1226DEBF338481DF2A45B6;
TopSHD 465AF893F78BCFBFF0374A79F53D09DD2EF58612BF666AA9E40A2D60763DFB58.
Reuse status: reimplemented.
Modifications: explicit partition capability, empirical bootstrap default,
generator-local sampling, provenance serialization, and no silent clamping.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Literal, Sequence

import torch
from torch import Tensor

from topogenfound.data.partitions import (
    EvaluationGraphView,
    TrainGraphView,
    require_train_view,
)


SizePriorMode = Literal[
    "empirical_bootstrap", "fixed_mean", "smoothed_categorical"
]


@dataclass
class TargetSizePrior:
    """Node-count distribution fitted only from target few-shot training graphs."""

    mode: SizePriorMode = "empirical_bootstrap"
    max_nodes: int = 512
    smoothing: float = 0.05
    _counts: tuple[int, ...] | None = field(default=None, init=False, repr=False)
    _view: TrainGraphView | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.mode not in {
            "empirical_bootstrap",
            "fixed_mean",
            "smoothed_categorical",
        }:
            raise ValueError(f"invalid size-prior mode: {self.mode!r}")
        if not isinstance(self.max_nodes, int) or isinstance(self.max_nodes, bool):
            raise ValueError("max_nodes must be an integer")
        if self.max_nodes < 2:
            raise ValueError("max_nodes must be at least two")
        if not 0.0 <= self.smoothing <= 1.0:
            raise ValueError("smoothing must be in [0, 1]")

    def fit(
        self,
        node_counts: Sequence[int],
        view: TrainGraphView | EvaluationGraphView,
    ) -> "TargetSizePrior":
        """Fit from literal train node counts, rejecting invalid sizes."""

        train_view = require_train_view(view)
        counts = tuple(node_counts)
        if not counts:
            raise ValueError("node_counts must not be empty")
        if any(
            not isinstance(count, int)
            or isinstance(count, bool)
            or count < 2
            or count > self.max_nodes
            for count in counts
        ):
            raise ValueError(
                f"every node count must be an integer in [2, {self.max_nodes}]"
            )
        self._counts = counts
        self._view = train_view
        return self

    def sample(self, num_samples: int, generator: torch.Generator) -> Tensor:
        """Sample counts using only the caller-provided random generator."""

        if self._counts is None:
            raise RuntimeError("TargetSizePrior.fit must be called before sample")
        if (
            not isinstance(num_samples, int)
            or isinstance(num_samples, bool)
            or num_samples < 1
        ):
            raise ValueError("num_samples must be a positive integer")

        counts = torch.tensor(self._counts, dtype=torch.long)
        if self.mode == "empirical_bootstrap":
            choices = torch.randint(
                len(counts), (num_samples,), generator=generator, dtype=torch.long
            )
            return counts[choices]
        if self.mode == "fixed_mean":
            rounded_mean = math.floor(sum(self._counts) / len(self._counts) + 0.5)
            return torch.full((num_samples,), rounded_mean, dtype=torch.long)

        support = torch.arange(2, self.max_nodes + 1, dtype=torch.long)
        empirical = torch.zeros(len(support), dtype=torch.float64)
        for count in self._counts:
            empirical[count - 2] += 1.0
        empirical /= empirical.sum()
        uniform = torch.full_like(empirical, 1.0 / len(empirical))
        probabilities = (1.0 - self.smoothing) * empirical + self.smoothing * uniform
        selected = torch.multinomial(
            probabilities, num_samples, replacement=True, generator=generator
        )
        return support[selected]

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration, fitted histogram, and train provenance."""

        if self._counts is None or self._view is None:
            raise RuntimeError("TargetSizePrior.fit must be called before serialization")
        histogram = Counter(self._counts)
        return {
            "mode": self.mode,
            "max_nodes": self.max_nodes,
            "smoothing": self.smoothing,
            "dataset_name": self._view.dataset_name,
            "split_hash": self._view.split_hash,
            "view_role": self._view.role,
            "num_observations": len(self._counts),
            "count_histogram": {
                str(count): frequency for count, frequency in sorted(histogram.items())
            },
        }

