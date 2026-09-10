"""Frozen V4 split capabilities and train-only repository access."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Literal, Protocol, Sequence, TypeVar

from topogenfound.data.fewshot import create_fewshot_view
from topogenfound.data.partitions import (
    EvaluationGraphView,
    PartitionAccessError,
    TrainGraphView,
    require_train_view,
)
from topogenfound.data.splits import DatasetSplit, create_ratio_split


FROZEN_DATASET_COUNTS = {
    "MUTAG": 188,
    "PROTEINS": 1113,
    "IMDB-BINARY": 1000,
    "ENZYMES": 600,
}
FROZEN_SOURCE_SPLIT_SEED = 42
FROZEN_SOURCE_SPLIT_RATIOS = (0.8, 0.1, 0.1)


def _canonical_hash(payload: object) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FrozenDatasetRegistry:
    """Content-addressed dataset counts and source split policy."""

    dataset_counts: tuple[tuple[str, int], ...]
    manifest_hash: str
    source_split_seed: int
    source_split_ratios: tuple[float, float, float]

    def __post_init__(self) -> None:
        names = tuple(name for name, _ in self.dataset_counts)
        if names != tuple(sorted(set(names))):
            raise ValueError("dataset registry names must be sorted and unique")
        if any(not name.strip() or count < 3 for name, count in self.dataset_counts):
            raise ValueError("dataset registry entries are invalid")
        if self.manifest_hash != _canonical_hash(dict(self.dataset_counts)):
            raise ValueError("dataset registry manifest hash mismatch")
        if (
            len(self.source_split_ratios) != 3
            or any(value <= 0.0 for value in self.source_split_ratios)
            or abs(sum(self.source_split_ratios) - 1.0) > 1e-9
        ):
            raise ValueError("source_split_ratios must be three positive fractions")
        if isinstance(self.source_split_seed, bool) or not isinstance(
            self.source_split_seed, int
        ):
            raise ValueError("source_split_seed must be an integer")

    @classmethod
    def accepted(cls) -> "FrozenDatasetRegistry":
        entries = tuple(sorted(FROZEN_DATASET_COUNTS.items()))
        return cls(
            dataset_counts=entries,
            manifest_hash=_canonical_hash(dict(entries)),
            source_split_seed=FROZEN_SOURCE_SPLIT_SEED,
            source_split_ratios=FROZEN_SOURCE_SPLIT_RATIOS,
        )

    def dataset_count(self, dataset_name: str) -> int:
        try:
            return dict(self.dataset_counts)[dataset_name]
        except KeyError as error:
            raise KeyError(
                f"dataset {dataset_name} has no frozen graph count"
            ) from error

    def source_split(self, dataset_name: str, seed: int | None = None) -> DatasetSplit:
        return create_ratio_split(
            dataset_name,
            self.dataset_count(dataset_name),
            self.source_split_seed if seed is None else int(seed),
            self.manifest_hash,
            self.source_split_ratios,
        )


def source_train_view(
    dataset_name: str,
    *,
    seed: int = FROZEN_SOURCE_SPLIT_SEED,
    registry: FrozenDatasetRegistry | None = None,
) -> TrainGraphView:
    """Reconstruct the accepted source split and expose only its train indices."""

    split = (registry or FrozenDatasetRegistry.accepted()).source_split(
        dataset_name, seed
    )
    return TrainGraphView(
        dataset_name=split.dataset_name,
        split_hash=split.split_hash,
        indices=split.train_indices,
        role="train",
    )


def target_fewshot_view(
    split: DatasetSplit, *, ratio: float, seed: int
) -> TrainGraphView:
    """Create a target few-shot capability exclusively from parent train."""

    return create_fewshot_view(split, ratio, seed)


RecordT = TypeVar("RecordT")


class _IndexedRepository(Protocol[RecordT]):
    def load_indices(
        self, name: str, indices: Sequence[int], **kwargs: object
    ) -> Sequence[RecordT]: ...


def load_train_only_records(
    repository: _IndexedRepository[RecordT],
    view: TrainGraphView | EvaluationGraphView,
    *,
    expected_role: Literal["train", "fewshot_train"],
    download: bool = False,
) -> tuple[RecordT, ...]:
    """Load exactly one train capability and verify returned identities."""

    if expected_role not in {"train", "fewshot_train"}:
        raise ValueError("expected_role must be train or fewshot_train")
    try:
        train_view = require_train_view(view)
    except PartitionAccessError:
        raise
    if train_view.role != expected_role:
        raise PartitionAccessError(
            f"expected role {expected_role!r}, received {train_view.role!r}"
        )
    records = tuple(
        repository.load_indices(
            train_view.dataset_name, train_view.indices, download=download
        )
    )
    if len(records) != len(train_view.indices):
        raise RuntimeError("train-only load count mismatch")
    expected_ids = tuple(
        f"{train_view.dataset_name}:{index}" for index in train_view.indices
    )
    actual_ids = tuple(str(getattr(record, "graph_id", "")) for record in records)
    actual_datasets = tuple(
        str(getattr(record, "dataset_id", "")) for record in records
    )
    if actual_ids != expected_ids or any(
        dataset != train_view.dataset_name for dataset in actual_datasets
    ):
        raise RuntimeError("train-only record identity mismatch")
    return records
