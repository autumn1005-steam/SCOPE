"""Content-addressed manifests for downloaded TU graph collections."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from topogenfound.data.graph_batch import GraphRecord


MANIFEST_SCHEMA_VERSION = 1


def hash_directory(path: Path) -> str:
    """Hash sorted relative file paths and bytes below an existing directory."""

    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(f"manifest directory does not exist: {root}")
    digest = sha256()
    for file_path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = file_path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with file_path.open("rb") as handle:
            while block := handle.read(1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class TUDatasetManifest:
    """Version and structural provenance for one cached TU dataset."""

    schema_version: int
    pyg_version: str
    tu_dataset_name: str
    raw_directory_hash: str
    processed_directory_hash: str
    graph_count: int
    node_count_min: int
    node_count_max: int
    node_count_mean: float
    edge_count_min: int
    edge_count_max: int
    edge_count_mean: float
    attributed: bool
    original_node_feature_dim: int
    download_timestamp: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible manifest record."""

        return asdict(self)


def build_dataset_manifest(
    name: str,
    graphs: Sequence[GraphRecord],
    *,
    raw_directory: Path,
    processed_directory: Path,
    attributed: bool,
    original_node_feature_dim: int,
    download_timestamp: str,
    pyg_version: str,
) -> TUDatasetManifest:
    """Build manifest statistics without inspecting any dataset partition."""

    if not graphs:
        raise ValueError("dataset manifest requires at least one graph")
    for graph in graphs:
        graph.validate()
        if graph.dataset_id != name:
            raise ValueError("graph dataset_id must match manifest dataset name")
    node_counts = np.asarray([graph.num_nodes for graph in graphs], dtype=np.int64)
    edge_counts = np.asarray(
        [int(graph.adjacency.sum().item() / 2) for graph in graphs], dtype=np.int64
    )
    return TUDatasetManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        pyg_version=pyg_version,
        tu_dataset_name=name,
        raw_directory_hash=hash_directory(raw_directory),
        processed_directory_hash=hash_directory(processed_directory),
        graph_count=len(graphs),
        node_count_min=int(node_counts.min()),
        node_count_max=int(node_counts.max()),
        node_count_mean=float(node_counts.mean()),
        edge_count_min=int(edge_counts.min()),
        edge_count_max=int(edge_counts.max()),
        edge_count_mean=float(edge_counts.mean()),
        attributed=bool(attributed),
        original_node_feature_dim=int(original_node_feature_dim),
        download_timestamp=download_timestamp,
    )


def save_dataset_manifest(
    manifests: Sequence[TUDatasetManifest], path: Path
) -> None:
    """Persist a deterministic multi-dataset manifest."""

    ordered = sorted(manifests, key=lambda item: item.tu_dataset_name)
    names = [item.tu_dataset_name for item in ordered]
    if len(set(names)) != len(names):
        raise ValueError("dataset manifest names must be unique")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "datasets": [item.to_dict() for item in ordered],
    }
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

