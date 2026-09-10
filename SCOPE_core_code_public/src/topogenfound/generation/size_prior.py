"""Deterministic target-few-shot-train-only node-count artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from typing import Sequence

import torch

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.data.partitions import TrainGraphView, require_train_view
from topogenfound.data.size_prior import TargetSizePrior
from topogenfound.models.prototypes.records import canonical_json_sha256, tensor_sha256


@dataclass(frozen=True)
class SizePriorConfig:
    component_seed: int
    mode: str = "empirical_bootstrap"

    def __post_init__(self) -> None:
        if isinstance(self.component_seed, bool) or not isinstance(self.component_seed, int) or self.component_seed < 0:
            raise ValueError("component_seed must be nonnegative")
        if self.mode != "empirical_bootstrap":
            raise ValueError("Phase C supports only empirical_bootstrap")


@dataclass(frozen=True)
class TargetSizePriorArtifact:
    dataset_name: str
    split_hash: str
    graph_ids: tuple[str, ...]
    node_counts: tuple[int, ...]
    max_nodes: int
    seed: int
    named_seed: int
    prior_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "mode": "empirical_bootstrap",
            "dataset_name": self.dataset_name,
            "split_hash": self.split_hash,
            "view_role": "fewshot_train",
            "graph_ids": list(self.graph_ids),
            "node_counts": list(self.node_counts),
            "max_nodes": self.max_nodes,
            "base_seed": self.seed,
            "component_name": "phase_c.node_count",
            "named_seed": self.named_seed,
            "prior_hash": self.prior_hash,
        }


def _prior_payload(records: Sequence[GraphRecord], view: TrainGraphView, max_nodes: int, seed: int, named_seed: int) -> dict[str, object]:
    return {
        "schema_version": 1,
        "mode": "empirical_bootstrap",
        "dataset_name": view.dataset_name,
        "split_hash": view.split_hash,
        "view_role": view.role,
        "graph_ids": [record.graph_id for record in records],
        "node_counts": [record.num_nodes for record in records],
        "max_nodes": max_nodes,
        "base_seed": seed,
        "component_name": "phase_c.node_count",
        "named_seed": named_seed,
    }


def _named_seed(base_seed: int) -> int:
    material = f"{base_seed}:phase_c.node_count".encode("utf-8")
    return int.from_bytes(sha256(material).digest()[:8], "big") % (2**63 - 1)


def fit_target_size_prior(
    records: Sequence[GraphRecord],
    view: TrainGraphView,
    *,
    max_nodes: int,
    config: SizePriorConfig,
) -> TargetSizePriorArtifact:
    """Fit an empirical prior using exactly the ordered few-shot train records."""

    train_view = require_train_view(view)
    if train_view.role != "fewshot_train":
        raise ValueError("Phase C size prior requires fewshot_train")
    ordered = tuple(records)
    if not ordered or len(ordered) != len(train_view.indices):
        raise ValueError("records must align one-to-one with the train view")
    if any(record.dataset_id != train_view.dataset_name for record in ordered):
        raise ValueError("record dataset differs from train view")
    expected_graph_ids = tuple(
        f"{train_view.dataset_name}:{index}" for index in train_view.indices
    )
    if tuple(record.graph_id for record in ordered) != expected_graph_ids:
        raise ValueError("records do not match the ordered few-shot view indices")
    if len({record.graph_id for record in ordered}) != len(ordered):
        raise ValueError("graph IDs must be unique")
    counts = tuple(record.num_nodes for record in ordered)
    if any(count > max_nodes for count in counts):
        raise ValueError("target training graph exceeds accepted max_nodes")
    TargetSizePrior("empirical_bootstrap", max_nodes).fit(counts, train_view)
    named_seed = _named_seed(config.component_seed)
    payload = _prior_payload(ordered, train_view, max_nodes, config.component_seed, named_seed)
    return TargetSizePriorArtifact(
        train_view.dataset_name,
        train_view.split_hash,
        tuple(record.graph_id for record in ordered),
        counts,
        max_nodes,
        config.component_seed,
        named_seed,
        canonical_json_sha256(payload),
    )


def sample_node_counts(prior: TargetSizePriorArtifact, *, count: int) -> torch.LongTensor:
    """Sample with a fresh component-owned CPU generator."""

    if not isinstance(prior, TargetSizePriorArtifact):
        raise TypeError("TargetSizePriorArtifact is required")
    view = TrainGraphView(prior.dataset_name, prior.split_hash, tuple(range(len(prior.node_counts))), "fewshot_train")
    model = TargetSizePrior("empirical_bootstrap", prior.max_nodes).fit(prior.node_counts, view)
    generator = torch.Generator(device="cpu").manual_seed(prior.named_seed)
    return model.sample(count, generator).cpu()


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(raw)
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _canonical_json(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def save_size_prior_artifacts(root: Path, prior: TargetSizePriorArtifact, samples: torch.Tensor) -> dict[str, Path]:
    """Persist canonical JSON plus one weights-only-safe sample tensor."""

    root = Path(root)
    paths = {
        "prior": root / "target_size_prior.json",
        "samples": root / "size_samples.pt",
        "manifest": root / "size_sampling_manifest.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("size-prior artifacts already exist")
    if samples.dtype != torch.long or samples.ndim != 1 or torch.any(samples < 2) or torch.any(samples > prior.max_nodes):
        raise ValueError("sampled node counts are invalid")
    _atomic_bytes(paths["prior"], _canonical_json(prior.to_dict()))
    descriptor, raw = tempfile.mkstemp(prefix=".size_samples.", suffix=".tmp", dir=root)
    os.close(descriptor)
    temporary = Path(raw)
    try:
        torch.save({"schema_version": 1, "node_counts": samples.detach().cpu().clone()}, temporary)
        os.replace(temporary, paths["samples"])
    finally:
        temporary.unlink(missing_ok=True)
    manifest = {
        "schema_version": 1,
        "prior_hash": prior.prior_hash,
        "node_counts_sha256": tensor_sha256(samples.cpu()),
        "sample_file_sha256": sha256(paths["samples"].read_bytes()).hexdigest(),
        "num_samples": int(samples.numel()),
    }
    _atomic_bytes(paths["manifest"], _canonical_json(manifest))
    load_size_samples(paths["samples"], paths["manifest"])
    return paths


def load_size_samples(samples_path: Path, manifest_path: Path) -> torch.LongTensor:
    """Safely reload and authenticate sampled counts."""

    payload = torch.load(Path(samples_path), map_location="cpu", weights_only=True)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if set(payload) != {"schema_version", "node_counts"} or payload["schema_version"] != 1:
        raise ValueError("size sample payload schema is invalid")
    samples = payload["node_counts"]
    if not isinstance(samples, torch.Tensor) or samples.dtype != torch.long or samples.ndim != 1:
        raise ValueError("size sample tensor is invalid")
    if sha256(Path(samples_path).read_bytes()).hexdigest() != manifest.get("sample_file_sha256") or tensor_sha256(samples) != manifest.get("node_counts_sha256") or samples.numel() != manifest.get("num_samples"):
        raise ValueError("size sample manifest differs from payload")
    return samples.clone()
