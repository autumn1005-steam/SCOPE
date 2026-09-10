"""Fail-closed bridge from accepted B2A/B2B evidence to graph decoding."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import torch

from topogenfound.models.decoders.dynamic import DynamicGraphDecoder
from topogenfound.models.prototypes.records import tensor_sha256
from topogenfound.training.stage1_checkpoint import (
    Stage1CheckpointPaths,
    load_stage1_checkpoint,
)


class PhaseCEvidenceError(RuntimeError):
    """Raised when upstream generation evidence is not exactly trusted."""


@dataclass(frozen=True)
class RunIdentity:
    target: str
    ratio: float
    seed: int

    def __post_init__(self) -> None:
        if not self.target or not math.isfinite(self.ratio) or not 0 < self.ratio <= 1:
            raise ValueError("invalid run identity")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("invalid run seed")


@dataclass(frozen=True)
class DynamicDecoderSpec:
    latent_dim: int
    max_nodes: int
    node_query_dim: int
    size_embedding_dim: int
    dataset_embedding_dim: int
    target_query_dim: int = 0


@dataclass(frozen=True)
class ValidatedGenerationEvidence:
    full_tangent_latents: torch.Tensor
    latent_sample_ids: tuple[str, ...]
    target_embedding: torch.Tensor
    decoder_state: Mapping[str, torch.Tensor]
    decoder_spec: DynamicDecoderSpec
    dependency_hashes: Mapping[str, str]
    coordinate_system: str = "tangent_at_origin"


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _load_stage1_without_lock(paths: Stage1CheckpointPaths) -> tuple[dict[str, object], dict[str, object]]:
    try:
        return load_stage1_checkpoint(paths, map_location="cpu")
    finally:
        paths.tensor_path.with_name(f".{paths.tensor_path.name}.lock").unlink(missing_ok=True)


def load_phase_c_generation_evidence(
    *,
    b1_root: Path,
    b2a_root: Path,
    b2b_root: Path,
    expected_identity: RunIdentity,
) -> ValidatedGenerationEvidence:
    # Upstream evidence audits are optional for the public core import path.
    # Import them only when this evidence-loading entry point is executed.
    from topogenfound.phase_b2a import audit_phase_b2a_artifact_directory
    from topogenfound.phase_b2b import audit_phase_b2b_artifact_directory
    """Audit the full upstream chain and expose immutable CPU decode inputs."""

    try:
        b2a_root = Path(b2a_root).resolve(strict=True)
        b2b_root = Path(b2b_root).resolve(strict=True)
        b1_root = Path(b1_root).resolve(strict=True)
        b2b_audit = audit_phase_b2b_artifact_directory(
            b2b_root, trusted_b1_root=b1_root, b2a_run_root=b2a_root
        )
        provenance = b2b_audit["provenance"]
        observed = RunIdentity(
            str(provenance["target"]), float(provenance["ratio"]), int(provenance["seed"])
        )
        if observed != expected_identity:
            raise PhaseCEvidenceError("upstream run identity differs from request")
        selected = tuple(str(item) for item in provenance["selected_source_names"])
        b2a_audit = audit_phase_b2a_artifact_directory(b2a_root, selected)
        stage_paths = Stage1CheckpointPaths(
            b2a_root / "stage1_checkpoint.pt", b2a_root / "stage1_checkpoint.json"
        )
        state, metadata = _load_stage1_without_lock(stage_paths)
        graph_ae = state.get("graph_ae")
        if not isinstance(graph_ae, dict):
            raise PhaseCEvidenceError("Stage-I GraphAE state is missing")
        decoder_state = {
            key.removeprefix("decoder."): value.detach().cpu().clone()
            for key, value in graph_ae.items()
            if isinstance(key, str) and key.startswith("decoder.") and isinstance(value, torch.Tensor)
        }
        if not decoder_state:
            raise PhaseCEvidenceError("Stage-I decoder state is missing")
        config = metadata["config"]["stage1"]
        bound = metadata["size_bound"]
        spec = DynamicDecoderSpec(
            latent_dim=int(config["latent_dim"]),
            max_nodes=int(bound["max_nodes"]),
            node_query_dim=int(config["node_query_dim"]),
            size_embedding_dim=int(config["size_embedding_dim"]),
            dataset_embedding_dim=int(config["dataset_embedding_dim"]),
        )
        latent_payload = torch.load(
            b2b_root / "sampling" / "target_conditioned_latents.pt",
            map_location="cpu",
            weights_only=True,
        )
        latent_manifest = json.loads(
            (b2b_root / "sampling" / "target_conditioned_manifest.json").read_text(encoding="utf-8")
        )
        latents = latent_payload["full_latent"].detach().cpu().to(torch.float32)
        if latents.ndim != 2 or latents.shape[1] != spec.latent_dim:
            raise PhaseCEvidenceError("B2B latent dimension differs from decoder")
        if list(latents.shape) != latent_manifest.get("shape") or tensor_sha256(latents) != latent_manifest.get("sample_hash"):
            raise PhaseCEvidenceError("B2B latent manifest differs from tensor")
        if not torch.isfinite(latents).all() or provenance.get("coordinate_system") != "tangent_at_origin":
            raise PhaseCEvidenceError("B2B latent coordinate evidence is invalid")
        target_payload = torch.load(
            b2a_root / "target" / "target_embedding.pt",
            map_location="cpu",
            weights_only=True,
        )
        target_embedding = target_payload["target_embedding"].detach().cpu().to(torch.float32)
        if target_embedding.shape != (spec.dataset_embedding_dim,) or not torch.isfinite(target_embedding).all():
            raise PhaseCEvidenceError("calibrated target embedding is invalid")
        checkpoint_hash = _file_sha256(stage_paths.tensor_path)
        if checkpoint_hash != provenance.get("stage1_checkpoint_hash"):
            raise PhaseCEvidenceError("Stage-I checkpoint hash differs from B2B provenance")
        dependencies = MappingProxyType({
            "b1_evidence_bundle_hash": str(provenance["b1_evidence_bundle_hash"]),
            "b2a_bundle_hash": str(provenance["b2a_bundle_hash"]),
            "b2b_provenance_sha256": _file_sha256(b2b_root / "provenance.json"),
            "stage1_decoder_checkpoint_sha256": checkpoint_hash,
            "target_embedding_sha256": tensor_sha256(target_embedding),
            "b2b_latent_sha256": tensor_sha256(latents),
        })
        if b2a_audit["artifact_sha256"]["target/target_embedding.pt"] != _file_sha256(b2a_root / "target/target_embedding.pt"):
            raise PhaseCEvidenceError("target embedding file is not in accepted B2A graph")
        return ValidatedGenerationEvidence(
            latents.clone(),
            tuple(f"target_conditioned:{index}" for index in range(latents.shape[0])),
            target_embedding.clone(),
            MappingProxyType(decoder_state),
            spec,
            dependencies,
        )
    except PhaseCEvidenceError:
        raise
    except Exception as error:
        raise PhaseCEvidenceError("Phase C upstream evidence validation failed") from error


def instantiate_frozen_decoder(evidence: ValidatedGenerationEvidence) -> DynamicGraphDecoder:
    """Reconstruct the accepted decoder exactly, with no trainable parameters."""

    if not isinstance(evidence, ValidatedGenerationEvidence):
        raise TypeError("validated evidence is required")
    spec = evidence.decoder_spec
    decoder = DynamicGraphDecoder(
        spec.latent_dim,
        spec.max_nodes,
        spec.node_query_dim,
        spec.size_embedding_dim,
        spec.dataset_embedding_dim,
        spec.target_query_dim,
    )
    decoder.load_state_dict(dict(evidence.decoder_state), strict=True)
    decoder.requires_grad_(False)
    decoder.eval()
    return decoder.cpu()
