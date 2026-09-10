"""Fixed graph-distribution summaries for Phase C."""

from __future__ import annotations

import networkx as nx
import numpy as np


def degree_histogram(graph: nx.Graph, width: int) -> np.ndarray:
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ValueError("degree histogram width must be a positive integer")
    values = np.zeros(width, dtype=np.float64)
    for _, degree in graph.degree():
        if degree >= width:
            raise ValueError(
                f"observed degree {degree} exceeds evaluation_degree_width "
                f"support [0,{width - 1}]"
            )
        values[degree] += 1.0
    return values


def clustering_histogram(graph: nx.Graph, bins: int = 100) -> np.ndarray:
    values = np.asarray(list(nx.clustering(graph).values()), dtype=np.float64)
    return np.histogram(values, bins=bins, range=(0.0, 1.0))[0].astype(np.float64)


def spectral_histogram(graph: nx.Graph, bins: int = 200) -> np.ndarray:
    count = graph.number_of_nodes()
    adjacency = nx.to_numpy_array(graph, nodelist=range(count), dtype=np.float64)
    degrees = adjacency.sum(axis=1)
    inverse = np.zeros_like(degrees)
    inverse[degrees > 0] = 1.0 / np.sqrt(degrees[degrees > 0])
    laplacian = np.eye(count) - inverse[:, None] * adjacency * inverse[None, :]
    if np.any(degrees == 0):
        laplacian[degrees == 0, degrees == 0] = 0.0
    eigenvalues = np.linalg.eigvalsh(laplacian)
    return np.histogram(eigenvalues, bins=bins, range=(-1e-5, 2.0))[0].astype(np.float64)


def distribution_summary(values: list[int]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(values)),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": int(array.min()),
        "max": int(array.max()),
    }
