"""Weights-only-safe generated graph artifact codec."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from typing import Mapping

import torch

from topogenfound.generation.strict import GeneratedGraphBatch
from topogenfound.models.prototypes.records import tensor_sha256


class PhaseCArtifactError(RuntimeError):
    """Raised when generated graph artifacts are unsafe or inconsistent."""


@dataclass(frozen=True)
class GeneratedGraphManifest:
    graph_file_sha256: str
    decoder_hash: str
    strict_config_hash: str
    records: tuple[Mapping[str, object], ...]


_PT_KEYS = {"schema_version", "adjacency", "node_counts", "edge_index_by_graph", "latent_row_indices", "graph_ids"}
_MANIFEST_KEYS = {"schema_version", "graph_file_sha256", "decoder_hash", "strict_config_hash", "latent_binding_hash", "records"}
_RECORD_KEYS = {"graph_id", "latent_sample_id", "latent_row_index", "latent_sha256", "node_count", "decoder_hash", "strict_config_hash", "adjacency_sha256", "edge_index_sha256"}


def _canonical_json(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _temporary(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    return Path(raw)


def _validate_batch(batch: GeneratedGraphBatch) -> None:
    adjacency = batch.adjacency
    if adjacency.dtype != torch.bool or adjacency.ndim != 3 or adjacency.shape[1] != adjacency.shape[2]:
        raise PhaseCArtifactError("adjacency must be Boolean [G,N,N]")
    count = adjacency.shape[0]
    if batch.node_counts.shape != (count,) or batch.node_counts.dtype != torch.long:
        raise PhaseCArtifactError("node counts are invalid")
    if batch.latent_row_indices.shape != (count,) or batch.latent_row_indices.dtype != torch.long:
        raise PhaseCArtifactError("latent row indices are invalid")
    if not torch.equal(batch.latent_row_indices.cpu(), torch.arange(count, dtype=torch.long)):
        raise PhaseCArtifactError("latent row indices must be the exact canonical row order")
    if len(batch.graph_ids) != count or len(set(batch.graph_ids)) != count or len(batch.edge_index_by_graph) != count:
        raise PhaseCArtifactError("graph identities are not one-to-one")
    maximum = adjacency.shape[1]
    for row, node_count in enumerate(batch.node_counts.tolist()):
        if not 1 <= node_count <= maximum:
            raise PhaseCArtifactError("node count is outside adjacency bounds")
        matrix = adjacency[row]
        if not torch.equal(matrix, matrix.T) or matrix.diagonal().any() or matrix[node_count:, :].any() or matrix[:, node_count:].any():
            raise PhaseCArtifactError("adjacency is not a padded undirected simple graph")
        edge_index = batch.edge_index_by_graph[row]
        if edge_index.dtype != torch.long or edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise PhaseCArtifactError("edge index must be LongTensor[2,E]")
        expected = torch.nonzero(torch.triu(matrix, diagonal=1), as_tuple=False).T.contiguous().to(torch.long)
        if not torch.equal(edge_index.cpu(), expected.cpu()):
            raise PhaseCArtifactError("edge index differs from adjacency or is not canonical")


def save_generated_graph_batch(
    root: Path,
    batch: GeneratedGraphBatch,
    *,
    latent_sample_ids: tuple[str, ...],
    latent_hashes: tuple[str, ...],
    decoder_hash: str,
    strict_config_hash: str,
) -> dict[str, Path]:
    """Atomically save a safe graph tensor batch and exact JSON bindings."""

    _validate_batch(batch)
    size = batch.adjacency.shape[0]
    if len(latent_sample_ids) != size or len(latent_hashes) != size:
        raise PhaseCArtifactError("latent identities do not align with graphs")
    if any(len(value) != 64 for value in (*latent_hashes, decoder_hash, strict_config_hash)):
        raise PhaseCArtifactError("artifact hashes must be SHA-256 hex strings")
    root = Path(root)
    paths = {"graphs": root / "generated_graphs.pt", "manifest": root / "generated_graph_manifest.json"}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("accepted graph artifact cannot be overwritten")
    payload = {
        "schema_version": 1,
        "adjacency": batch.adjacency.detach().cpu().clone(),
        "node_counts": batch.node_counts.detach().cpu().clone(),
        "edge_index_by_graph": tuple(edge.detach().cpu().clone() for edge in batch.edge_index_by_graph),
        "latent_row_indices": batch.latent_row_indices.detach().cpu().clone(),
        "graph_ids": tuple(batch.graph_ids),
    }
    temporary = _temporary(paths["graphs"])
    try:
        torch.save(payload, temporary)
        os.replace(temporary, paths["graphs"])
    finally:
        temporary.unlink(missing_ok=True)
    records: list[dict[str, object]] = []
    for row, graph_id in enumerate(batch.graph_ids):
        count = int(batch.node_counts[row])
        records.append({
            "graph_id": graph_id,
            "latent_sample_id": latent_sample_ids[row],
            "latent_row_index": int(batch.latent_row_indices[row]),
            "latent_sha256": latent_hashes[row],
            "node_count": count,
            "decoder_hash": decoder_hash,
            "strict_config_hash": strict_config_hash,
            "adjacency_sha256": tensor_sha256(batch.adjacency[row, :count, :count].cpu()),
            "edge_index_sha256": tensor_sha256(batch.edge_index_by_graph[row].cpu()),
        })
    manifest = {
        "schema_version": 1,
        "graph_file_sha256": sha256(paths["graphs"].read_bytes()).hexdigest(),
        "decoder_hash": decoder_hash,
        "strict_config_hash": strict_config_hash,
        "latent_binding_hash": sha256(_canonical_json([
            {"latent_sample_id": item["latent_sample_id"], "latent_sha256": item["latent_sha256"]}
            for item in records
        ])).hexdigest(),
        "records": records,
    }
    temporary = _temporary(paths["manifest"])
    try:
        temporary.write_bytes(_canonical_json(manifest))
        os.replace(temporary, paths["manifest"])
    finally:
        temporary.unlink(missing_ok=True)
    load_generated_graph_batch(paths["graphs"], paths["manifest"])
    return paths


def validate_generated_graph_manifest(graphs_path: Path, manifest_path: Path) -> GeneratedGraphManifest:
    """Authenticate the exact PT schema and every graph binding."""

    payload = torch.load(Path(graphs_path), map_location="cpu", weights_only=True)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) != _PT_KEYS or payload.get("schema_version") != 1:
        raise PhaseCArtifactError("graph PT schema has missing or extra keys")
    if not isinstance(manifest, dict) or set(manifest) != _MANIFEST_KEYS or manifest.get("schema_version") != 1:
        raise PhaseCArtifactError("graph manifest schema has missing or extra keys")
    if sha256(Path(graphs_path).read_bytes()).hexdigest() != manifest["graph_file_sha256"]:
        raise PhaseCArtifactError("graph file hash differs from manifest")
    batch = GeneratedGraphBatch(payload["adjacency"], payload["node_counts"], tuple(payload["edge_index_by_graph"]), payload["latent_row_indices"], tuple(payload["graph_ids"]))
    _validate_batch(batch)
    records = manifest["records"]
    if not isinstance(records, list) or len(records) != len(batch.graph_ids):
        raise PhaseCArtifactError("graph manifest row count differs")
    for row, record in enumerate(records):
        if not isinstance(record, dict) or set(record) != _RECORD_KEYS:
            raise PhaseCArtifactError("graph record schema has missing or extra keys")
        if not isinstance(record["latent_sample_id"], str) or not record["latent_sample_id"]:
            raise PhaseCArtifactError("latent sample identity is invalid")
        if not isinstance(record["latent_sha256"], str) or len(record["latent_sha256"]) != 64 or any(character not in "0123456789abcdef" for character in record["latent_sha256"]):
            raise PhaseCArtifactError("latent sample hash is invalid")
        count = int(batch.node_counts[row])
        expected = {
            "graph_id": batch.graph_ids[row],
            "latent_row_index": int(batch.latent_row_indices[row]),
            "node_count": count,
            "decoder_hash": manifest["decoder_hash"],
            "strict_config_hash": manifest["strict_config_hash"],
            "adjacency_sha256": tensor_sha256(batch.adjacency[row, :count, :count]),
            "edge_index_sha256": tensor_sha256(batch.edge_index_by_graph[row]),
        }
        if any(record.get(key) != value for key, value in expected.items()):
            raise PhaseCArtifactError("graph manifest row differs from tensor payload")
    binding_hash = sha256(_canonical_json([
        {"latent_sample_id": record["latent_sample_id"], "latent_sha256": record["latent_sha256"]}
        for record in records
    ])).hexdigest()
    if manifest["latent_binding_hash"] != binding_hash:
        raise PhaseCArtifactError("latent binding digest differs from graph records")
    return GeneratedGraphManifest(str(manifest["graph_file_sha256"]), str(manifest["decoder_hash"]), str(manifest["strict_config_hash"]), tuple(records))


def load_generated_graph_batch(graphs_path: Path, manifest_path: Path) -> GeneratedGraphBatch:
    """Return a validated safe graph batch."""

    validate_generated_graph_manifest(graphs_path, manifest_path)
    payload = torch.load(Path(graphs_path), map_location="cpu", weights_only=True)
    return GeneratedGraphBatch(payload["adjacency"].clone(), payload["node_counts"].clone(), tuple(edge.clone() for edge in payload["edge_index_by_graph"]), payload["latent_row_indices"].clone(), tuple(payload["graph_ids"]))
