"""Runtime capabilities that prevent evaluation partitions entering training.

Source projects: TEMPOFOUND target-training-only protocol and TopSHD split flow.
Source paths: audited concepts in docs/CODEBASE_MAPPING.md and
docs/ARCHITECTURE_DESIGN.md.
Source snapshots: TEMPOFOUND 1ABD250C4AD75E10B6990390FCC7E49452BC31FABF1226DEBF338481DF2A45B6;
TopSHD 465AF893F78BCFBFF0374A79F53D09DD2EF58612BF666AA9E40A2D60763DFB58.
Reuse status: reimplemented.
Modifications: separate immutable train/evaluation capabilities and fail-fast
runtime enforcement for static graph datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Literal, Protocol, TypeVar


TrainRole = Literal["train", "fewshot_train", "inner_train", "inner_calibration"]
EvaluationRole = Literal["validation", "test"]


class PartitionAccessError(RuntimeError):
    """Raised when evaluation data is passed to a train-only component."""


def require_safe_dataset_component(value: str) -> str:
    """Return one filesystem-safe dataset identity component."""

    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
        or PureWindowsPath(value).drive
        or any(character in '<>:"|?*' for character in value)
    ):
        raise ValueError("dataset identity must be a single safe path component")
    return value


def _validate_identity(
    dataset_name: str, split_hash: str, indices: tuple[int, ...]
) -> None:
    require_safe_dataset_component(dataset_name)
    if not split_hash.strip():
        raise ValueError("split_hash must not be empty")
    if not indices:
        raise ValueError("indices must not be empty")
    if any(not isinstance(index, int) or isinstance(index, bool) for index in indices):
        raise ValueError("indices must contain integers")
    if any(index < 0 for index in indices):
        raise ValueError("indices must be nonnegative")
    if len(set(indices)) != len(indices):
        raise ValueError("indices must be unique")


@dataclass(frozen=True)
class TrainGraphView:
    """Immutable capability for a training-derived graph subset."""

    dataset_name: str
    split_hash: str
    indices: tuple[int, ...]
    role: TrainRole = "train"

    def __post_init__(self) -> None:
        _validate_identity(self.dataset_name, self.split_hash, self.indices)
        if self.role not in {
            "train",
            "fewshot_train",
            "inner_train",
            "inner_calibration",
        }:
            raise ValueError(f"invalid train role: {self.role!r}")


@dataclass(frozen=True)
class EvaluationGraphView:
    """Immutable capability for validation or test graphs."""

    dataset_name: str
    split_hash: str
    indices: tuple[int, ...]
    role: EvaluationRole

    def __post_init__(self) -> None:
        _validate_identity(self.dataset_name, self.split_hash, self.indices)
        if self.role not in {"validation", "test"}:
            raise ValueError(f"invalid evaluation role: {self.role!r}")


ReturnT_co = TypeVar("ReturnT_co", covariant=True)


class TrainOnlyConsumer(Protocol[ReturnT_co]):
    """Structural type for callables that require a training capability."""

    def __call__(self, view: TrainGraphView) -> ReturnT_co:
        """Consume training-derived graphs only."""
        ...


def require_train_view(
    view: TrainGraphView | EvaluationGraphView,
) -> TrainGraphView:
    """Return a training capability or reject evaluation data explicitly."""

    if not isinstance(view, TrainGraphView):
        role = getattr(view, "role", type(view).__name__)
        raise PartitionAccessError(
            f"train-only component rejected partition role {role!r}"
        )
    return view

