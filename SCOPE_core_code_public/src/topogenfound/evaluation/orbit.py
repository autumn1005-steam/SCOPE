"""Explicit optional ORCA capability for graphlet Orbit MMD."""

from __future__ import annotations

from pathlib import Path
from hashlib import sha256
import subprocess
import tempfile

import networkx as nx
import numpy as np

from topogenfound.evaluation.mmd import gaussian_emd_mmd


def orbit_dependency_status(executable: Path | None) -> tuple[bool, str]:
    if executable is None:
        return False, "ORCA executable was not configured"
    path = Path(executable)
    if not path.is_file():
        return False, "configured ORCA executable does not exist"
    return True, "configured ORCA executable will be compatibility-probed during evaluation"


def orbit_dependency_fingerprint(executable: Path | None) -> dict[str, object]:
    """Return a provenance-safe identity for the optional executable."""

    if executable is None:
        return {"interface_version": "orca-node-4-cli-v1", "configured": False, "sha256": None, "size_bytes": None}
    path = Path(executable)
    if not path.is_file():
        return {"interface_version": "orca-node-4-cli-v1", "configured": True, "sha256": None, "size_bytes": None}
    return {"interface_version": "orca-node-4-cli-v1", "configured": True, "sha256": sha256(path.read_bytes()).hexdigest(), "size_bytes": path.stat().st_size}


def _counts(executable: Path, graph: nx.Graph) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="topogenfound-orca-") as raw:
        root = Path(raw)
        input_path, output_path = root / "graph.in", root / "orbits.out"
        with input_path.open("w", encoding="ascii", newline="\n") as handle:
            handle.write(f"{graph.number_of_nodes()} {graph.number_of_edges()}\n")
            for left, right in sorted((min(u, v), max(u, v)) for u, v in graph.edges()):
                handle.write(f"{left} {right}\n")
        subprocess.run(
            [str(executable), "node", "4", str(input_path), str(output_path)],
            check=True,
            capture_output=True,
            timeout=60,
        )
        rows: list[list[float]] = []
        for line in output_path.read_text(encoding="ascii").splitlines():
            fields = line.strip().split()
            if len(fields) == 15:
                rows.append([float(value) for value in fields])
        if len(rows) != graph.number_of_nodes():
            raise RuntimeError("ORCA output does not contain one 15-orbit row per node")
        return np.asarray(rows, dtype=np.float64).sum(axis=0) / graph.number_of_nodes()


def orbit_mmd(reference: list[nx.Graph], generated: list[nx.Graph], executable: Path) -> float:
    reference_features = [_counts(executable, graph) for graph in reference]
    generated_features = [_counts(executable, graph) for graph in generated]
    return gaussian_emd_mmd(reference_features, generated_features, width=15, sigma=30.0, distance_scaling=1.0)
