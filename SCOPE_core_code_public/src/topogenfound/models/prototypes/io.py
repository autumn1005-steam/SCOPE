"""Mutually bound safe tensor/JSON persistence for prototype banks."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch

from topogenfound.models.prototypes.records import (
    PrototypeRecord,
    canonical_json_sha256,
    tensor_sha256,
)


@dataclass(frozen=True)
class PrototypeBankPaths:
    tensor_path: Path
    metadata_path: Path


def canonical_bank_tensor_payload_sha256(payload: dict[str, object]) -> str:
    centers = payload["centers"]
    sizes = payload["cluster_sizes"]
    assignments = payload["assignments"]
    if not isinstance(centers, torch.Tensor) or not isinstance(sizes, torch.Tensor) or not isinstance(assignments, dict):
        raise ValueError("prototype tensor payload types are invalid")
    return canonical_json_sha256(
        {
            "centers_sha256": tensor_sha256(centers),
            "cluster_sizes_sha256": tensor_sha256(sizes),
            "assignments": {
                source: tensor_sha256(value) for source, value in sorted(assignments.items())
            },
        }
    )


def save_prototype_bank(bank, path: Path) -> PrototypeBankPaths:
    bank.validate()
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    paths = PrototypeBankPaths(root / "prototype_bank.pt", root / "prototype_bank.json")
    payload: dict[str, object] = {
        "centers": torch.stack([record.center for record in bank.records]),
        "cluster_sizes": torch.tensor([record.cluster_size for record in bank.records], dtype=torch.long),
        "assignments": {source: value for source, value in bank.cluster_assignments.items()},
    }
    metadata = bank.metadata_dict()
    metadata["tensor_payload_sha256"] = canonical_bank_tensor_payload_sha256(payload)
    payload["metadata_sha256"] = canonical_json_sha256(metadata)
    temporary_tensor = paths.tensor_path.with_suffix(".pt.tmp")
    torch.save(payload, temporary_tensor)
    temporary_tensor.replace(paths.tensor_path)
    temporary_metadata = paths.metadata_path.with_suffix(".json.tmp")
    temporary_metadata.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary_metadata.replace(paths.metadata_path)
    return paths


def load_prototype_bank(paths: PrototypeBankPaths):
    from topogenfound.models.prototypes.bank import HierarchicalPrototypeBank

    metadata = json.loads(Path(paths.metadata_path).read_text(encoding="utf-8"))
    payload = torch.load(paths.tensor_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or set(payload) != {"centers", "cluster_sizes", "assignments", "metadata_sha256"}:
        raise ValueError("prototype tensor payload has invalid keys")
    if payload["metadata_sha256"] != canonical_json_sha256(metadata):
        raise ValueError("prototype metadata SHA-256 mismatch")
    expected_tensor_digest = metadata.pop("tensor_payload_sha256", None)
    if expected_tensor_digest != canonical_bank_tensor_payload_sha256(payload):
        raise ValueError("prototype tensor payload SHA-256 mismatch")
    if metadata.get("schema_version") != 2:
        raise ValueError("unsupported prototype metadata schema")
    records_metadata = metadata.get("records")
    centers, sizes, assignments = payload["centers"], payload["cluster_sizes"], payload["assignments"]
    if not isinstance(centers, torch.Tensor):
        raise ValueError("prototype centers must be a tensor")
    if not isinstance(sizes, torch.Tensor) or sizes.dtype != torch.long:
        raise ValueError("prototype cluster_sizes must be a torch.long tensor")
    if not isinstance(assignments, dict):
        raise ValueError("prototype assignments must be a mapping")
    if (
        not isinstance(records_metadata, list)
        or centers.ndim != 2
        or centers.shape[1] < 1
        or not torch.is_floating_point(centers)
        or not torch.isfinite(centers).all()
        or sizes.ndim != 1
        or torch.any(sizes < 0)
    ):
        raise ValueError("prototype artifact counts are invalid")
    if len(records_metadata) != len(centers) or len(centers) != len(sizes):
        raise ValueError("prototype artifact counts differ")
    size_values = sizes.tolist()
    records = tuple(
        PrototypeRecord(
            **record_metadata,
            center=centers[index],
            cluster_size=size_values[index],
        )
        for index, record_metadata in enumerate(records_metadata)
    )
    domain_records = tuple(record for record in records if record.level == "domain")
    cluster_records = tuple(record for record in records if record.level == "cluster")
    source_graph_ids = {
        source: tuple(graph_ids) for source, graph_ids in metadata["source_graph_ids"].items()
    }
    bank = HierarchicalPrototypeBank(
        domain_records,
        cluster_records,
        assignments,
        source_graph_ids,
        metadata["curvature_magnitude"],
        metadata["sectional_curvature"],
        metadata["num_clusters"],
        metadata["backend"],
        metadata["seed"],
        metadata["n_init"],
        metadata["max_iter"],
    )
    if bank.metadata_dict() != metadata:
        raise ValueError("prototype metadata does not round trip exactly")
    return bank


__all__ = [
    "PrototypeBankPaths",
    "canonical_bank_tensor_payload_sha256",
    "load_prototype_bank",
    "save_prototype_bank",
]
