"""Leakage-safe deterministic evaluation of generated topology-only graphs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping, Sequence

import networkx as nx
import numpy as np
import torch
from scipy.stats import wasserstein_distance

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.data.partitions import EvaluationGraphView, TrainGraphView, require_train_view
from topogenfound.evaluation.graph_statistics import (
    clustering_histogram,
    degree_histogram,
    distribution_summary,
    spectral_histogram,
)
from topogenfound.evaluation.mmd import MMD_IMPLEMENTATION_VERSION, gaussian_emd_mmd
from topogenfound.evaluation.orbit import orbit_dependency_fingerprint, orbit_dependency_status, orbit_mmd
from topogenfound.generation.strict import GeneratedGraphBatch


@dataclass(frozen=True)
class MetricValue:
    value: float | None
    status: Literal["ok", "unavailable", "invalid"]
    reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {"value": self.value, "status": self.status, "reason": self.reason}


@dataclass(frozen=True)
class EvaluationConfig:
    evaluation_degree_width: int
    clustering_bins: int = 100
    spectral_bins: int = 200
    degree_sigma: float = 1.0
    clustering_sigma: float = 0.1
    spectral_sigma: float = 1.0
    orbit_executable: Path | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if (
            isinstance(self.evaluation_degree_width, bool)
            or not isinstance(self.evaluation_degree_width, int)
            or self.evaluation_degree_width < 2
        ):
            raise ValueError("evaluation_degree_width must be an integer >= 2")


@dataclass(frozen=True)
class GenerationEvaluationResult:
    metrics: Mapping[str, MetricValue]
    summaries: Mapping[str, object]
    implementation_version: str
    evaluation_degree_width: int

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "implementation_version": self.implementation_version,
            "evaluation_degree_width": self.evaluation_degree_width,
            "metrics": {name: value.to_dict() for name, value in self.metrics.items()},
            "summaries": dict(self.summaries),
        }


def _graph(adjacency: torch.Tensor, count: int) -> nx.Graph:
    matrix = adjacency[:count, :count].detach().cpu().to(torch.bool).numpy()
    return nx.from_numpy_array(matrix)


def _metric(callable_) -> MetricValue:
    try:
        value = float(callable_())
        if not math.isfinite(value):
            raise ValueError("metric is non-finite")
        return MetricValue(value, "ok")
    except Exception as error:
        return MetricValue(None, "invalid", str(error))


def _unique_fraction(graphs: Sequence[nx.Graph]) -> float:
    representatives: list[nx.Graph] = []
    for graph in graphs:
        if not any(nx.is_isomorphic(graph, prior) for prior in representatives):
            representatives.append(graph)
    return len(representatives) / len(graphs)


def _novel_fraction(graphs: Sequence[nx.Graph], training: Sequence[nx.Graph]) -> float:
    return sum(not any(nx.is_isomorphic(graph, reference) for reference in training) for graph in graphs) / len(graphs)


def evaluate_generated_graphs(
    generated: GeneratedGraphBatch,
    *,
    reference_records: Sequence[GraphRecord],
    final_reference: EvaluationGraphView | TrainGraphView,
    novelty_records: Sequence[GraphRecord],
    novelty_reference: TrainGraphView,
    config: EvaluationConfig,
    allow_train_reference: bool = False,
) -> GenerationEvaluationResult:
    """Evaluate after generation; final reference has no path back to generation."""

    if allow_train_reference:
        reference_view = require_train_view(
            final_reference
        )
        if reference_view.role != "fewshot_train":
            raise ValueError(
                "development reference must be fewshot_train"
            )
    else:
        if (
            not isinstance(
                final_reference,
                EvaluationGraphView,
            )
            or final_reference.role != "test"
        ):
            raise ValueError(
                "final reference must be the designated test view"
            )
        reference_view = final_reference

    train = require_train_view(
        novelty_reference
    )
    if train.role != "fewshot_train":
        raise ValueError("novelty reference must be fewshot_train")
    references = tuple(reference_records)
    novelty = tuple(novelty_records)
    if not references or len(references) != len(reference_view.indices):
        raise ValueError("reference records do not align with final evaluation view")
    if not novelty or len(novelty) != len(train.indices):
        raise ValueError("novelty records do not align with few-shot view")
    if any(record.dataset_id != reference_view.dataset_name for record in references) or any(record.dataset_id != train.dataset_name for record in novelty):
        raise ValueError("record dataset differs from capability")
    expected_reference_ids = tuple(
        f"{reference_view.dataset_name}:{index}" for index in reference_view.indices
    )
    expected_novelty_ids = tuple(
        f"{train.dataset_name}:{index}" for index in train.indices
    )
    if tuple(record.graph_id for record in references) != expected_reference_ids:
        raise ValueError("reference records do not match ordered reference indices")
    if tuple(record.graph_id for record in novelty) != expected_novelty_ids:
        raise ValueError("novelty records do not match ordered few-shot indices")
    generated_graphs = [_graph(generated.adjacency[row], int(generated.node_counts[row])) for row in range(len(generated.graph_ids))]
    reference_graphs = [_graph(record.adjacency, record.num_nodes) for record in references]
    novelty_graphs = [_graph(record.adjacency, record.num_nodes) for record in novelty]
    width = config.evaluation_degree_width
    # Materialize fixed-width vectors before metric exception wrapping so an
    # undersized frozen support aborts the run instead of becoming an invalid
    # metric or silently dropping degree mass.
    reference_degree = [degree_histogram(graph, width) for graph in reference_graphs]
    generated_degree = [degree_histogram(graph, width) for graph in generated_graphs]
    metrics: dict[str, MetricValue] = {
        "degree_mmd": _metric(lambda: gaussian_emd_mmd(reference_degree, generated_degree, width=width, sigma=config.degree_sigma, distance_scaling=float(width))),
        "clustering_mmd": _metric(lambda: gaussian_emd_mmd([clustering_histogram(g, config.clustering_bins) for g in reference_graphs], [clustering_histogram(g, config.clustering_bins) for g in generated_graphs], width=config.clustering_bins, sigma=config.clustering_sigma, distance_scaling=float(config.clustering_bins))),
        "spectral_mmd": _metric(lambda: gaussian_emd_mmd([spectral_histogram(g, config.spectral_bins) for g in reference_graphs], [spectral_histogram(g, config.spectral_bins) for g in generated_graphs], width=config.spectral_bins, sigma=config.spectral_sigma, distance_scaling=float(config.spectral_bins))),
        "validity": MetricValue(1.0, "ok"),
        "uniqueness": MetricValue(_unique_fraction(generated_graphs), "ok"),
        "novelty": MetricValue(_novel_fraction(generated_graphs, novelty_graphs), "ok"),
        "connected_ratio": MetricValue(sum(nx.is_connected(graph) for graph in generated_graphs) / len(generated_graphs), "ok"),
        "components": MetricValue(sum(nx.number_connected_components(graph) for graph in generated_graphs) / len(generated_graphs), "ok"),
    }
    available, reason = orbit_dependency_status(config.orbit_executable)
    if not available:
        metrics["orbit_mmd"] = MetricValue(None, "unavailable", reason)
    else:
        try:
            metrics["orbit_mmd"] = MetricValue(
                orbit_mmd(reference_graphs, generated_graphs, Path(config.orbit_executable)), "ok"
            )
        except Exception as error:
            metrics["orbit_mmd"] = MetricValue(None, "unavailable", f"ORCA compatibility probe failed: {error}")
    generated_nodes = [graph.number_of_nodes() for graph in generated_graphs]
    reference_nodes = [graph.number_of_nodes() for graph in reference_graphs]
    generated_edges = [graph.number_of_edges() for graph in generated_graphs]
    reference_edges = [graph.number_of_edges() for graph in reference_graphs]
    metrics["node_count_wasserstein"] = MetricValue(float(wasserstein_distance(reference_nodes, generated_nodes)), "ok")
    metrics["edge_count_wasserstein"] = MetricValue(float(wasserstein_distance(reference_edges, generated_edges)), "ok")
    summaries = {
        "generated_node_counts": distribution_summary(generated_nodes),
        "reference_node_counts": distribution_summary(reference_nodes),
        "generated_edge_counts": distribution_summary(generated_edges),
        "reference_edge_counts": distribution_summary(reference_edges),
        "reference_role": reference_view.role,
        "reference_split_hash": reference_view.split_hash,
        "novelty_role": train.role,
        "novelty_split_hash": train.split_hash,
        "evaluation_seed": config.seed,
        "evaluation_degree_width": width,
        "orbit_dependency": orbit_dependency_fingerprint(config.orbit_executable),
    }
    return GenerationEvaluationResult(
        MappingProxyType(metrics), MappingProxyType(summaries),
        MMD_IMPLEMENTATION_VERSION, width,
    )
