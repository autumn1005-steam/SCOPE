"""Strict, immutable configuration for the Phase B2A Stage-I MVP."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Stage1Settings:
    latent_dim: int
    hidden_dim: int
    dataset_embedding_dim: int
    node_query_dim: int
    size_embedding_dim: int
    learning_rate: float
    weight_decay: float
    total_optimizer_steps: int
    gradient_accumulation_steps: int
    batch_size: int
    topology_warmup_steps: int
    beta_kl: float
    checkpoint_every_steps: int
    source_sampling: str
    validation_interval_steps: int
    num_workers: int
    persistent_workers: bool


@dataclass(frozen=True)
class TopologyWeights:
    degree: float
    spectral: float
    triangle: float
    transitivity: float
    assortativity: float
    wedge: float


@dataclass(frozen=True)
class PrototypeSettings:
    geometry: str
    curvature_magnitude: float
    num_clusters_per_domain: int
    clustering_space: str
    kmeans_n_init: int
    kmeans_max_iter: int
    backend: str
    seed: int
    domain_temperature: float
    cluster_temperature: float
    aggregation: str


@dataclass(frozen=True)
class QuerySettings:
    mode: str
    hidden_dim: int


@dataclass(frozen=True)
class AttentionSettings:
    strategy: str
    distance: str
    weighting: str
    domain_temperature: float
    cluster_temperature: float


@dataclass(frozen=True)
class TargetCalibrationSettings:
    optimizer_steps: int
    learning_rate: float
    source_embedding_initialization: str
    degree_weight: float
    clustering_weight: float


@dataclass(frozen=True)
class SmokeSettings:
    target: str
    ratio: float
    source_graph_cap: int
    stage1_optimizer_steps: int
    topology_warmup_steps: int
    target_calibration_steps: int


@dataclass(frozen=True)
class Stage1Config:
    phase: str
    seed: int
    stage1: Stage1Settings
    topology_weights: TopologyWeights
    prototype: PrototypeSettings
    query: QuerySettings
    attention: AttentionSettings
    target_calibration: TargetCalibrationSettings
    smoke: SmokeSettings


_ROOT_KEYS = {
    "phase", "seed", "stage1", "topology_weights", "prototype", "query",
    "attention", "target_calibration", "smoke",
}


def _parse_yaml_or_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml
        except ModuleNotFoundError as error:
            raise RuntimeError("non-JSON YAML requires the declared PyYAML dependency") from error
        payload = yaml.safe_load(text)
    if not isinstance(payload, dict):
        raise ValueError("configuration root must be a mapping")
    return payload


def _mapping(payload: dict[str, Any], name: str, keys: set[str]) -> dict[str, Any]:
    value = payload.get(name)
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{name} section has missing or unexpected keys")
    return value


def _integer(value: object, label: str, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _number(
    value: object,
    label: str,
    minimum: float | None = None,
    maximum: float | None = None,
    *,
    exclusive_minimum: bool = False,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    if minimum is not None and (
        number <= minimum if exclusive_minimum else number < minimum
    ):
        comparison = ">" if exclusive_minimum else ">="
        raise ValueError(f"{label} must be {comparison} {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{label} must be <= {maximum}")
    return number


def _string(value: object, label: str, allowed: set[str] | None = None) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string")
    if allowed is not None and value not in allowed:
        raise ValueError(f"{label} has an unsupported value")
    return value


def load_stage1_config(path: Path) -> Stage1Config:
    """Load the exact B2A Stage-I schema without changing Phase A loading."""

    payload = _parse_yaml_or_json(Path(path))
    if set(payload) != _ROOT_KEYS:
        raise ValueError("configuration has missing or unexpected top-level keys")
    if payload["phase"] != "B2A":
        raise ValueError("only B2A configurations are accepted")
    seed = _integer(payload["seed"], "seed")

    stage1 = _mapping(payload, "stage1", set(Stage1Settings.__dataclass_fields__))
    stage1_config = Stage1Settings(
        latent_dim=_integer(stage1["latent_dim"], "stage1.latent_dim", 1),
        hidden_dim=_integer(stage1["hidden_dim"], "stage1.hidden_dim", 1),
        dataset_embedding_dim=_integer(stage1["dataset_embedding_dim"], "stage1.dataset_embedding_dim", 1),
        node_query_dim=_integer(stage1["node_query_dim"], "stage1.node_query_dim", 1),
        size_embedding_dim=_integer(stage1["size_embedding_dim"], "stage1.size_embedding_dim", 1),
        learning_rate=_number(
            stage1["learning_rate"], "stage1.learning_rate", 0.0,
            exclusive_minimum=True,
        ),
        weight_decay=_number(stage1["weight_decay"], "stage1.weight_decay", 0.0),
        total_optimizer_steps=_integer(stage1["total_optimizer_steps"], "stage1.total_optimizer_steps", 1),
        gradient_accumulation_steps=_integer(stage1["gradient_accumulation_steps"], "stage1.gradient_accumulation_steps", 1),
        batch_size=_integer(stage1["batch_size"], "stage1.batch_size", 1),
        topology_warmup_steps=_integer(stage1["topology_warmup_steps"], "stage1.topology_warmup_steps", 0),
        beta_kl=_number(stage1["beta_kl"], "stage1.beta_kl", 0.0),
        checkpoint_every_steps=_integer(stage1["checkpoint_every_steps"], "stage1.checkpoint_every_steps", 1),
        source_sampling=_string(
            stage1["source_sampling"],
            "stage1.source_sampling",
            {"uniform", "target_weighted"},
        ),
        validation_interval_steps=_integer(stage1["validation_interval_steps"], "stage1.validation_interval_steps", 1),
        num_workers=_integer(stage1["num_workers"], "stage1.num_workers", 0),
        persistent_workers=stage1["persistent_workers"],
    )
    if not isinstance(stage1_config.persistent_workers, bool):
        raise ValueError("stage1.persistent_workers must be a boolean")

    weights = _mapping(payload, "topology_weights", set(TopologyWeights.__dataclass_fields__))
    topology_weights = TopologyWeights(**{
        key: _number(value, f"topology_weights.{key}", 0.0)
        for key, value in weights.items()
    })
    prototype = _mapping(payload, "prototype", set(PrototypeSettings.__dataclass_fields__))
    prototype_config = PrototypeSettings(
        geometry=_string(prototype["geometry"], "prototype.geometry", {"poincare"}),
        curvature_magnitude=_number(
            prototype["curvature_magnitude"], "prototype.curvature_magnitude", 0.0,
            exclusive_minimum=True,
        ),
        num_clusters_per_domain=_integer(prototype["num_clusters_per_domain"], "prototype.num_clusters_per_domain", 1),
        clustering_space=_string(prototype["clustering_space"], "prototype.clustering_space", {"tangent"}),
        kmeans_n_init=_integer(prototype["kmeans_n_init"], "prototype.kmeans_n_init", 1),
        kmeans_max_iter=_integer(prototype["kmeans_max_iter"], "prototype.kmeans_max_iter", 1),
        backend=_string(prototype["backend"], "prototype.backend", {"sklearn"}),
        seed=_integer(prototype["seed"], "prototype.seed"),
        domain_temperature=_number(
            prototype["domain_temperature"], "prototype.domain_temperature", 0.0,
            exclusive_minimum=True,
        ),
        cluster_temperature=_number(
            prototype["cluster_temperature"], "prototype.cluster_temperature", 0.0,
            exclusive_minimum=True,
        ),
        aggregation=_string(prototype["aggregation"], "prototype.aggregation", {"tangent_barycenter"}),
    )
    query = _mapping(payload, "query", set(QuerySettings.__dataclass_fields__))
    query_config = QuerySettings(
        mode=_string(query["mode"], "query.mode", {"mean_query"}),
        hidden_dim=_integer(query["hidden_dim"], "query.hidden_dim", 1),
    )
    attention = _mapping(payload, "attention", set(AttentionSettings.__dataclass_fields__))
    attention_config = AttentionSettings(
        strategy=_string(attention["strategy"], "attention.strategy", {"hierarchical"}),
        distance=_string(attention["distance"], "attention.distance", {"poincare"}),
        weighting=_string(attention["weighting"], "attention.weighting", {"target_conditioned"}),
        domain_temperature=_number(
            attention["domain_temperature"], "attention.domain_temperature", 0.0,
            exclusive_minimum=True,
        ),
        cluster_temperature=_number(
            attention["cluster_temperature"], "attention.cluster_temperature", 0.0,
            exclusive_minimum=True,
        ),
    )
    calibration = _mapping(payload, "target_calibration", set(TargetCalibrationSettings.__dataclass_fields__))
    calibration_config = TargetCalibrationSettings(
        optimizer_steps=_integer(calibration["optimizer_steps"], "target_calibration.optimizer_steps", 1),
        learning_rate=_number(
            calibration["learning_rate"], "target_calibration.learning_rate", 0.0,
            exclusive_minimum=True,
        ),
        source_embedding_initialization=_string(
            calibration["source_embedding_initialization"],
            "target_calibration.source_embedding_initialization",
            {"weighted_source_mean"},
        ),
        degree_weight=_number(calibration["degree_weight"], "target_calibration.degree_weight", 0.0),
        clustering_weight=_number(calibration["clustering_weight"], "target_calibration.clustering_weight", 0.0),
    )
    smoke = _mapping(payload, "smoke", set(SmokeSettings.__dataclass_fields__))
    smoke_config = SmokeSettings(
        target=_string(smoke["target"], "smoke.target"),
        ratio=_number(
            smoke["ratio"], "smoke.ratio", 0.0, 1.0, exclusive_minimum=True
        ),
        source_graph_cap=_integer(smoke["source_graph_cap"], "smoke.source_graph_cap", 1),
        stage1_optimizer_steps=_integer(smoke["stage1_optimizer_steps"], "smoke.stage1_optimizer_steps", 1),
        topology_warmup_steps=_integer(smoke["topology_warmup_steps"], "smoke.topology_warmup_steps", 0),
        target_calibration_steps=_integer(smoke["target_calibration_steps"], "smoke.target_calibration_steps", 1),
    )
    return Stage1Config(
        phase="B2A", seed=seed, stage1=stage1_config,
        topology_weights=topology_weights, prototype=prototype_config,
        query=query_config, attention=attention_config,
        target_calibration=calibration_config, smoke=smoke_config,
    )
