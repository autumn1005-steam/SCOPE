"""Auditable access to the six supported TU graph collections."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.data.registry import DatasetRegistry
from topogenfound.data.structural_features import build_structural_node_features


DatasetFactory = Callable[[Path, str], Iterable[Any]]


@dataclass(frozen=True)
class LoadedTUCollection:
    """Converted graphs plus raw feature and cache provenance."""

    records: tuple[GraphRecord, ...]
    attributed: bool
    original_node_feature_dim: int
    raw_directory: Path
    processed_directory: Path


def _default_dataset_factory(root: Path, name: str) -> Any:
    from torch_geometric.datasets import TUDataset

    return TUDataset(root=str(root), name=name)


def _simple_adjacency(edge_index: Tensor, num_nodes: int) -> Tensor:
    if not isinstance(num_nodes, int) or isinstance(num_nodes, bool) or num_nodes < 2:
        raise ValueError("TU graph must contain at least two nodes")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2,E]")
    adjacency = torch.zeros(num_nodes, num_nodes, dtype=torch.float32)
    if edge_index.numel():
        edge_index = edge_index.to(dtype=torch.long, device="cpu")
        if torch.any(edge_index < 0) or torch.any(edge_index >= num_nodes):
            raise ValueError("edge_index contains an invalid node index")
        adjacency[edge_index[0], edge_index[1]] = 1.0
    adjacency = torch.maximum(adjacency, adjacency.T)
    adjacency.fill_diagonal_(0.0)
    return adjacency


class TUGraphRepository:
    """Convert cached or explicitly downloaded PyG TU datasets to records."""

    def __init__(
        self,
        root: Path,
        *,
        dataset_factory: DatasetFactory | None = None,
        laplacian_pe_dim: int = 4,
        rw_steps: Sequence[int] = (),
        feature_mode: str = "structural",
    ) -> None:
        self.root = Path(root)
        self._dataset_factory = dataset_factory or _default_dataset_factory
        self.laplacian_pe_dim = laplacian_pe_dim
        self.rw_steps = tuple(rw_steps)
        if feature_mode not in {"structural", "constant"}:
            raise ValueError("feature_mode must be structural or constant")
        self.feature_mode = feature_mode

    @staticmethod
    def supported_names() -> tuple[str, ...]:
        """Return the exact supported dataset allowlist."""

        return DatasetRegistry.names()

    @staticmethod
    def _canonical_name(name: str) -> str:
        normalized = name.strip().upper().replace("_", "-").replace(" ", "-")
        if normalized not in DatasetRegistry.names():
            raise KeyError(
                f"unknown dataset {name!r}; supported datasets: "
                + ", ".join(DatasetRegistry.names())
            )
        return normalized

    def load(
        self,
        name: str,
        *,
        download: bool = False,
        max_nodes: int | None = None,
    ) -> tuple[GraphRecord, ...]:
        """Return topology-only records without silently downloading/truncating."""

        return self.load_collection(
            name, download=download, max_nodes=max_nodes
        ).records

    def load_collection(
        self,
        name: str,
        *,
        download: bool = False,
        max_nodes: int | None = None,
    ) -> LoadedTUCollection:
        """Return records and the original attributed-data metadata."""

        canonical = self._canonical_name(name)
        dataset_root = self.root / canonical
        if not download and not dataset_root.exists():
            raise FileNotFoundError(
                f"TU dataset {canonical} is not cached at {dataset_root}; "
                "pass download=True explicitly"
            )
        dataset = self._dataset_factory(dataset_root, canonical)
        records: list[GraphRecord] = []
        attributed = False
        original_feature_dim = 0
        for index, graph in enumerate(dataset):
            num_nodes = int(graph.num_nodes)
            if max_nodes is not None and num_nodes > max_nodes:
                raise ValueError(
                    f"graph with {num_nodes} nodes exceeds configured "
                    f"max_nodes={max_nodes}"
                )
            adjacency = _simple_adjacency(graph.edge_index, num_nodes)
            original_features = getattr(graph, "x", None)
            if original_features is not None:
                attributed = True
                dimension = 1 if original_features.ndim == 1 else int(original_features.shape[1])
                original_feature_dim = max(original_feature_dim, dimension)
            node_features = (
                build_structural_node_features(
                    adjacency, self.laplacian_pe_dim, self.rw_steps
                )
                if self.feature_mode == "structural"
                else torch.ones(num_nodes, 1)
            )
            record = GraphRecord(
                adjacency=adjacency,
                node_features=node_features,
                dataset_id=canonical,
                graph_id=f"{canonical}:{index}",
            )
            record.validate()
            records.append(record)
        if not records:
            raise ValueError(f"TU dataset {canonical} contains no graphs")
        return LoadedTUCollection(
            records=tuple(records),
            attributed=attributed,
            original_node_feature_dim=original_feature_dim,
            raw_directory=Path(
                getattr(dataset, "raw_dir", dataset_root / canonical / "raw")
            ),
            processed_directory=Path(
                getattr(dataset, "processed_dir", dataset_root / canonical / "processed")
            ),
        )

    def load_indices(
        self,
        name: str,
        indices: Sequence[int],
        *,
        download: bool = False,
        max_nodes: int | None = None,
    ) -> tuple[GraphRecord, ...]:
        """Convert only specified original PyG graph indices without reindexing."""

        canonical = self._canonical_name(name)
        dataset_root = self.root / canonical
        if not download and not dataset_root.exists():
            raise FileNotFoundError(
                f"TU dataset {canonical} is not cached at {dataset_root}; "
                "pass download=True explicitly"
            )
        requested = tuple(indices)
        if not requested or any(
            not isinstance(index, int) or isinstance(index, bool) or index < 0
            for index in requested
        ):
            raise ValueError("indices must be nonempty nonnegative integers")
        if len(set(requested)) != len(requested):
            raise ValueError("indices must be unique")
        dataset = self._dataset_factory(dataset_root, canonical)
        records: list[GraphRecord] = []
        for index in requested:
            if index >= len(dataset):
                raise ValueError("requested graph index is out of range")
            graph = dataset[index]
            num_nodes = int(graph.num_nodes)
            if max_nodes is not None and num_nodes > max_nodes:
                raise ValueError(
                    f"graph with {num_nodes} nodes exceeds configured "
                    f"max_nodes={max_nodes}"
                )
            adjacency = _simple_adjacency(graph.edge_index, num_nodes)
            node_features = (
                build_structural_node_features(
                    adjacency, self.laplacian_pe_dim, self.rw_steps
                )
                if self.feature_mode == "structural"
                else torch.ones(num_nodes, 1)
            )
            record = GraphRecord(
                adjacency,
                node_features,
                canonical,
                f"{canonical}:{index}",
            )
            record.validate()
            records.append(record)
        return tuple(records)
