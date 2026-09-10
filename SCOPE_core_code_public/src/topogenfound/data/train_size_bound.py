"""Frozen graph-size limits derived exclusively from training partitions."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.data.partitions import EvaluationGraphView, TrainGraphView, require_train_view

if TYPE_CHECKING:
    from topogenfound.selection.probe import TrainGraphProvider


@dataclass(frozen=True)
class TrainOnlySizeBound:
    """A fixed maximum graph size with its train-only split provenance."""

    max_nodes: int
    source_split_hashes: Mapping[str, str]
    target_fewshot_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_split_hashes",
            MappingProxyType(dict(sorted(self.source_split_hashes.items()))),
        )

    @classmethod
    def fit(
        cls,
        source_views: Mapping[str, TrainGraphView | EvaluationGraphView],
        target_view: TrainGraphView | EvaluationGraphView,
        provider: TrainGraphProvider,
    ) -> "TrainOnlySizeBound":
        """Fit from selected source train and target few-shot train records only."""

        target = require_train_view(target_view)
        if target.role != "fewshot_train":
            raise ValueError("target size evidence must be fewshot_train")

        checked_sources: dict[str, TrainGraphView] = {}
        for name, view in source_views.items():
            source = require_train_view(view)
            if name != source.dataset_name:
                raise ValueError("source mapping key and view dataset identity must match")
            if source.role != "train":
                raise ValueError("source size evidence must be train")
            checked_sources[name] = source

        record_groups: list[Sequence[GraphRecord]] = [
            provider.get_graphs(view) for _, view in sorted(checked_sources.items())
        ]
        record_groups.append(provider.get_graphs(target))
        records = tuple(record for group in record_groups for record in group)
        if not records:
            raise ValueError("train-only size evidence must contain at least one graph")
        return cls(
            max(record.num_nodes for record in records),
            {name: view.split_hash for name, view in sorted(checked_sources.items())},
            target.split_hash,
        )

    def validate_records(self, records: Iterable[GraphRecord]) -> None:
        """Reject, rather than truncate, graphs above the frozen training bound."""

        oversized = [
            (record.dataset_id, record.graph_id, record.num_nodes)
            for record in records
            if record.num_nodes > self.max_nodes
        ]
        if oversized:
            raise ValueError(
                f"graphs exceed frozen train-only max_nodes={self.max_nodes}: {oversized}"
            )
