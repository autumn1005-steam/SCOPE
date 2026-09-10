"""Train-only topology-domain signatures for static graph collections.

Source projects: TEMPOFOUND domain-signature logic and TopSHD topology metrics.
Source paths: audited concepts in docs/CODEBASE_MAPPING.md and
docs/ARCHITECTURE_DESIGN.md.
Source snapshots: TEMPOFOUND 1ABD250C4AD75E10B6990390FCC7E49452BC31FABF1226DEBF338481DF2A45B6;
TopSHD 465AF893F78BCFBFF0374A79F53D09DD2EF58612BF666AA9E40A2D60763DFB58.
Reuse status: reimplemented for independent static graphs.
Modifications: immutable split provenance, explicit undefined-statistic reasons,
closed-form triangle/wedge densities, and normalized-Laplacian summaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

import networkx as nx
import numpy as np

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.data.partitions import EvaluationGraphView, TrainGraphView, require_train_view


@dataclass(frozen=True)
class DatasetTopologySignature:
    """Fixed-width dataset signature with explicit split provenance."""

    dataset_name: str
    split_hash: str
    view_role: str
    num_graphs: int
    spectral_k: int
    node_count_mean: float
    node_count_std: float
    node_count_q25: float
    node_count_q50: float
    node_count_q75: float
    edge_count_mean: float
    edge_count_std: float
    edge_count_q25: float
    edge_count_q50: float
    edge_count_q75: float
    density_mean: float
    degree_mean: float
    degree_std: float
    degree_skew: float
    clustering_mean: float
    transitivity_mean: float
    assortativity_mean: float
    component_count_mean: float
    connected_ratio: float
    algebraic_connectivity_mean: float
    triangle_density_mean: float
    wedge_density_mean: float
    normalized_laplacian_eigenvalue_mean: tuple[float, ...]
    normalized_laplacian_eigenvalue_std: tuple[float, ...]
    invalid_reasons: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-ready values without replacing NaN by zero."""

        payload = asdict(self)
        payload["normalized_laplacian_eigenvalue_mean"] = list(
            self.normalized_laplacian_eigenvalue_mean
        )
        payload["normalized_laplacian_eigenvalue_std"] = list(
            self.normalized_laplacian_eigenvalue_std
        )
        return payload

    def save_json(self, path: Path, config: Mapping[str, Any] | None = None) -> None:
        """Save the signature and optional computation configuration."""

        payload = self.to_dict()
        if config is not None:
            payload["config"] = dict(config)
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=True) + "\n",
            encoding="utf-8",
        )


def _distribution(values: Sequence[float]) -> tuple[float, float, float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    return (
        float(array.mean()),
        float(array.std(ddof=0)),
        float(np.quantile(array, 0.25)),
        float(np.quantile(array, 0.50)),
        float(np.quantile(array, 0.75)),
    )


def _safe_mean(name: str, values: Sequence[float], reasons: dict[str, str]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    invalid_count = len(values) - len(finite)
    if not finite:
        reasons[name] = "undefined for every training graph"
        return math.nan
    if invalid_count:
        reasons[name] = f"undefined for {invalid_count} training graph(s)"
    return float(np.mean(finite))


def _degree_skew(degrees: np.ndarray, reasons: dict[str, str]) -> float:
    standard_deviation = float(degrees.std(ddof=0))
    if standard_deviation == 0.0:
        reasons["degree_skew"] = "undefined for a constant degree distribution"
        return math.nan
    centered = (degrees - degrees.mean()) / standard_deviation
    return float(np.mean(centered**3))


def _normalized_laplacian_eigenvalues(adjacency: np.ndarray) -> np.ndarray:
    degree = adjacency.sum(axis=1)
    inverse_sqrt = np.zeros_like(degree, dtype=np.float64)
    nonisolated = degree > 0
    inverse_sqrt[nonisolated] = 1.0 / np.sqrt(degree[nonisolated])
    normalized_adjacency = inverse_sqrt[:, None] * adjacency * inverse_sqrt[None, :]
    laplacian = np.eye(len(adjacency), dtype=np.float64) - normalized_adjacency
    isolate_indices = np.flatnonzero(~nonisolated)
    laplacian[isolate_indices, isolate_indices] = 0.0
    return np.linalg.eigvalsh(laplacian)


def compute_topology_signature(
    graphs: Sequence[GraphRecord],
    view: TrainGraphView | EvaluationGraphView,
    spectral_k: int = 8,
) -> DatasetTopologySignature:
    """Compute a topology signature exclusively from authorized train graphs."""

    train_view = require_train_view(view)
    if not graphs:
        raise ValueError("at least one graph is required")
    if len(graphs) != len(train_view.indices):
        raise ValueError("graph count must equal the number of view indices")
    if any(graph.dataset_id != train_view.dataset_name for graph in graphs):
        raise ValueError("every graph dataset_id must match the train view dataset")
    if not isinstance(spectral_k, int) or isinstance(spectral_k, bool) or spectral_k < 1:
        raise ValueError("spectral_k must be a positive integer")
    for graph in graphs:
        graph.validate()

    reasons: dict[str, str] = {}
    node_counts: list[float] = []
    edge_counts: list[float] = []
    densities: list[float] = []
    all_degrees: list[float] = []
    clusterings: list[float] = []
    transitivities: list[float] = []
    assortativities: list[float] = []
    component_counts: list[float] = []
    connected: list[float] = []
    algebraic_connectivities: list[float] = []
    triangle_densities: list[float] = []
    wedge_densities: list[float] = []
    spectra: list[np.ndarray] = []

    for record in graphs:
        adjacency = record.adjacency.detach().cpu().numpy().astype(np.float64)
        num_nodes = len(adjacency)
        degree = adjacency.sum(axis=1)
        edge_count = float(adjacency.sum() / 2.0)
        nx_graph = nx.from_numpy_array(adjacency)
        component_count = nx.number_connected_components(nx_graph)
        triangles = float(np.trace(adjacency @ adjacency @ adjacency) / 6.0)
        triples = float(np.sum(degree * (degree - 1.0) / 2.0))
        possible_triples = 3.0 * math.comb(num_nodes, 3) if num_nodes >= 3 else 0.0

        node_counts.append(float(num_nodes))
        edge_counts.append(edge_count)
        densities.append(float(nx.density(nx_graph)))
        all_degrees.extend(degree.tolist())
        clusterings.extend(nx.clustering(nx_graph).values())
        transitivities.append(float(nx.transitivity(nx_graph)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            assortativities.append(float(nx.degree_assortativity_coefficient(nx_graph)))
        component_counts.append(float(component_count))
        connected.append(float(component_count == 1))
        laplacian_eigenvalues = np.linalg.eigvalsh(np.diag(degree) - adjacency)
        algebraic_connectivities.append(float(max(0.0, laplacian_eigenvalues[1])))
        possible_triangles = math.comb(num_nodes, 3) if num_nodes >= 3 else 0
        triangle_densities.append(
            triangles / possible_triangles if possible_triangles else math.nan
        )
        wedge_densities.append(
            triples / possible_triples if possible_triples else math.nan
        )
        spectra.append(_normalized_laplacian_eigenvalues(adjacency))

    node_summary = _distribution(node_counts)
    edge_summary = _distribution(edge_counts)
    degree_array = np.asarray(all_degrees, dtype=np.float64)
    spectral_means: list[float] = []
    spectral_stds: list[float] = []
    for position in range(spectral_k):
        values = [float(spectrum[position]) for spectrum in spectra if position < len(spectrum)]
        key = f"normalized_laplacian_eigenvalue_{position}"
        if values:
            spectral_means.append(float(np.mean(values)))
            spectral_stds.append(float(np.std(values, ddof=0)))
        else:
            spectral_means.append(math.nan)
            spectral_stds.append(math.nan)
            reasons[key] = "no training graph has this eigenvalue position"

    return DatasetTopologySignature(
        dataset_name=train_view.dataset_name,
        split_hash=train_view.split_hash,
        view_role=train_view.role,
        num_graphs=len(graphs),
        spectral_k=spectral_k,
        node_count_mean=node_summary[0], node_count_std=node_summary[1],
        node_count_q25=node_summary[2], node_count_q50=node_summary[3],
        node_count_q75=node_summary[4], edge_count_mean=edge_summary[0],
        edge_count_std=edge_summary[1], edge_count_q25=edge_summary[2],
        edge_count_q50=edge_summary[3], edge_count_q75=edge_summary[4],
        density_mean=float(np.mean(densities)),
        degree_mean=float(degree_array.mean()),
        degree_std=float(degree_array.std(ddof=0)),
        degree_skew=_degree_skew(degree_array, reasons),
        clustering_mean=float(np.mean(clusterings)),
        transitivity_mean=float(np.mean(transitivities)),
        assortativity_mean=_safe_mean("assortativity_mean", assortativities, reasons),
        component_count_mean=float(np.mean(component_counts)),
        connected_ratio=float(np.mean(connected)),
        algebraic_connectivity_mean=float(np.mean(algebraic_connectivities)),
        triangle_density_mean=_safe_mean("triangle_density_mean", triangle_densities, reasons),
        wedge_density_mean=_safe_mean("wedge_density_mean", wedge_densities, reasons),
        normalized_laplacian_eigenvalue_mean=tuple(spectral_means),
        normalized_laplacian_eigenvalue_std=tuple(spectral_stds),
        invalid_reasons=reasons,
    )
