"""Discrete realizations for SCOPE projected edge probabilities.

The default path converts the continuous expected-degree budget into a nearby
integer graphical sequence and realizes that sequence with an affinity-aware
Havel--Hakimi construction.  The legacy fixed 0.5 threshold is retained only
as an explicit ablation mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math

import networkx as nx
import numpy as np
import torch
from torch import Tensor, nn

from .local_closure import DISTRIBUTIONAL_CLOSURE_BIN_EDGES


DCLR_SEARCH_IMPLEMENTATION_VERSION = "scope-v2.4-hotfix1-vectorized-local-delta-v1"
DISTRIBUTIONAL_DCLR_IMPLEMENTATION_VERSION = "scope-v2.4.2-distributional-cdf-local-delta-v1"
DIAGNOSTIC_SCHEMA_VERSION = "scope-v2.4.2-dclr-diagnostics-v2"

@dataclass(frozen=True)
class HardProjectionConfig:
    mode: str = "degree_clustering_feasible"
    threshold: float = 0.5
    graphical_repair_limit: int = 4096
    triangle_swap_rounds: int = 32
    triangle_candidate_edges: int = 64
    local_closure_swap_rounds: int = 0
    local_closure_candidate_edges: int = 64
    swap_rounds: int = 4
    swap_candidate_edges: int = 32

    def __post_init__(self) -> None:
        if self.mode not in {
            "degree_clustering_distributional_dclr_feasible",
            "degree_clustering_dclr_feasible",
            "degree_clustering_feasible",
            "degree_feasible",
            "threshold",
        }:
            raise ValueError(
                "hard projection mode must be 'degree_clustering_distributional_dclr_feasible', "
                "'degree_clustering_dclr_feasible', 'degree_clustering_feasible', "
                "'degree_feasible', or 'threshold'"
            )
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must lie in [0,1]")
        if self.graphical_repair_limit < 1:
            raise ValueError("graphical_repair_limit must be positive")
        if self.triangle_swap_rounds < 0 or self.triangle_candidate_edges < 2:
            raise ValueError("invalid triangle-aware swap configuration")
        if self.local_closure_swap_rounds < 0 or self.local_closure_candidate_edges < 2:
            raise ValueError("invalid local-closure swap configuration")
        if self.swap_rounds < 0 or self.swap_candidate_edges < 2:
            raise ValueError("invalid affinity swap configuration")


@dataclass(frozen=True)
class HardProjectionResult:
    adjacency: Tensor
    integer_degrees: Tensor
    max_integer_degree_error: Tensor
    graphical_repair_steps: Tensor
    target_transitivity: Tensor
    realized_transitivity: Tensor
    target_triangle_count: Tensor
    realized_triangle_count: Tensor
    transitivity_abs_error: Tensor
    triangle_swap_steps: Tensor
    mode: str
    local_closure_error_before: Tensor | None = None
    local_closure_error_after: Tensor | None = None
    local_closure_swap_steps: Tensor | None = None
    triangle_count_drift: Tensor | None = None
    realized_local_clustering: Tensor | None = None
    distributional_local_closure_error_before: Tensor | None = None
    distributional_local_closure_error_after: Tensor | None = None
    realized_distributional_local_clustering: Tensor | None = None


def _validate(probabilities: Tensor, target_degrees: Tensor, node_mask: Tensor) -> None:
    if probabilities.ndim != 3 or probabilities.shape[1] != probabilities.shape[2]:
        raise ValueError("probabilities must have shape [B,N,N]")
    if target_degrees.shape != probabilities.shape[:2]:
        raise ValueError("target_degrees must have shape [B,N]")
    if node_mask.shape != probabilities.shape[:2] or node_mask.dtype is not torch.bool:
        raise ValueError("node_mask must be boolean with shape [B,N]")
    if not probabilities.is_floating_point() or not target_degrees.is_floating_point():
        raise ValueError("probabilities and target_degrees must be floating point")
    if probabilities.device != target_degrees.device or probabilities.device != node_mask.device:
        raise ValueError("hard projection inputs must share a device")
    if probabilities.dtype != target_degrees.dtype:
        raise ValueError("probabilities and target_degrees must share a dtype")
    if not torch.isfinite(probabilities).all() or not torch.isfinite(target_degrees).all():
        raise ValueError("hard projection inputs must be finite")
    if torch.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("probabilities must lie in [0,1]")
    if not torch.allclose(probabilities, probabilities.transpose(1, 2), atol=1e-6, rtol=0.0):
        raise ValueError("probabilities must be symmetric")
    diagonal = torch.diagonal(probabilities, dim1=1, dim2=2)
    if torch.count_nonzero(diagonal).item() != 0:
        raise ValueError("probability diagonal must be zero")
    for row in range(probabilities.shape[0]):
        count = int(node_mask[row].sum().item())
        if count < 2 or not bool(node_mask[row, :count].all()) or bool(node_mask[row, count:].any()):
            raise ValueError("node_mask must be contiguous active-prefix support")
        active = target_degrees[row, :count]
        if torch.any(active < 0.0) or torch.any(active > float(count - 1) + 1e-6):
            raise ValueError("target degrees are outside graph support")
        if torch.count_nonzero(target_degrees[row, count:]).item() != 0:
            raise ValueError("padded target degrees must be zero")


def _node_signature(probabilities: Tensor) -> list[tuple[float, float, float, float]]:
    # Row-multiset summaries are invariant to a simultaneous node permutation.
    # They provide deterministic affinity-profile tie breaking without using node ids.
    p = probabilities.detach().to(device="cpu", dtype=torch.float64)
    sorted_rows = torch.sort(p, dim=1, descending=True).values
    width = min(8, p.shape[1])
    weights = torch.arange(width, 0, -1, dtype=p.dtype)
    top_signature = (sorted_rows[:, :width] * weights[None]).sum(dim=1)
    square = p.square().sum(dim=1)
    cube = p.pow(3).sum(dim=1)
    maximum = p.max(dim=1).values
    return [
        (float(top_signature[i]), float(square[i]), float(cube[i]), float(maximum[i]))
        for i in range(p.shape[0])
    ]


def _sum_preserving_integer_round(
    target: Tensor,
    signatures: list[tuple[float, float, float, float]],
) -> list[int]:
    n = target.numel()
    values = [float(value) for value in target.tolist()]
    edge_count = int(math.floor(0.5 * sum(values) + 0.5))
    edge_count = min(max(edge_count, 0), n * (n - 1) // 2)
    desired_sum = 2 * edge_count

    rounded = [min(max(int(math.floor(value)), 0), n - 1) for value in values]
    difference = desired_sum - sum(rounded)

    if difference > 0:
        order = sorted(
            range(n),
            key=lambda i: (
                -(values[i] - math.floor(values[i])),
                -signatures[i][0],
                -signatures[i][1],
                -signatures[i][2],
            ),
        )
        while difference > 0:
            progressed = False
            for index in order:
                if rounded[index] < n - 1:
                    rounded[index] += 1
                    difference -= 1
                    progressed = True
                    if difference == 0:
                        break
            if not progressed:
                raise RuntimeError("integer degree rounding exhausted upper capacity")
    elif difference < 0:
        order = sorted(
            range(n),
            key=lambda i: (
                values[i] - math.floor(values[i]),
                signatures[i][0],
                signatures[i][1],
                signatures[i][2],
            ),
        )
        while difference < 0:
            progressed = False
            for index in order:
                if rounded[index] > 0:
                    rounded[index] -= 1
                    difference += 1
                    progressed = True
                    if difference == 0:
                        break
            if not progressed:
                raise RuntimeError("integer degree rounding exhausted lower capacity")

    return rounded


def _repair_to_graphical(
    degrees: list[int],
    target: Tensor,
    signatures: list[tuple[float, float, float, float]],
    *,
    limit: int,
) -> tuple[list[int], int]:
    if nx.is_graphical(degrees, method="eg"):
        return degrees, 0

    values = [float(value) for value in target.tolist()]
    repaired = list(degrees)
    n = len(repaired)

    for step in range(1, limit + 1):
        donors = [i for i, degree in enumerate(repaired) if degree > 0]
        receivers = [i for i, degree in enumerate(repaired) if degree < n - 1]
        candidates: list[tuple[float, float, tuple[float, ...], int, int]] = []
        for donor in donors:
            for receiver in receivers:
                if donor == receiver or repaired[donor] < repaired[receiver] + 2:
                    continue
                old_error = (repaired[donor] - values[donor]) ** 2 + (
                    repaired[receiver] - values[receiver]
                ) ** 2
                new_error = (repaired[donor] - 1 - values[donor]) ** 2 + (
                    repaired[receiver] + 1 - values[receiver]
                ) ** 2
                spread_after = float((repaired[donor] - 1) - (repaired[receiver] + 1))
                tie = tuple(-value for value in signatures[donor]) + signatures[receiver]
                candidates.append((new_error - old_error, spread_after, tie, donor, receiver))
        if not candidates:
            raise RuntimeError("unable to repair integer degree budget to a graphical sequence")
        _, _, _, donor, receiver = min(candidates)
        repaired[donor] -= 1
        repaired[receiver] += 1
        if nx.is_graphical(repaired, method="eg"):
            return repaired, step

    raise RuntimeError("graphical degree repair exceeded its fixed iteration budget")


def _degree_preserving_affinity_swaps(
    adjacency: np.ndarray,
    probabilities: np.ndarray,
    *,
    rounds: int,
    candidate_edges: int,
    target_triangles: float | None = None,
) -> np.ndarray:
    if rounds <= 0:
        return adjacency
    adjacency = adjacency.copy()
    current_triangles = _triangle_count(adjacency) if target_triangles is not None else None
    for _ in range(rounds):
        edges = np.argwhere(np.triu(adjacency, k=1))
        if len(edges) < 2:
            break
        scores = probabilities[edges[:, 0], edges[:, 1]]
        low = np.argsort(scores, kind="stable")[: min(candidate_edges, len(edges))]
        chosen = edges[low]
        chosen_scores = scores[low]
        chosen_common = _common_neighbor_counts(adjacency, chosen[:, 0], chosen[:, 1])
        if len(chosen) < 2:
            break
        orientations = _candidate_triangle_delta(
            adjacency, chosen, chosen_common, chosen_scores, probabilities
        )
        best: tuple[float, int, int] | None = None
        for orientation, values in enumerate(orientations, start=1):
            _, _, _, _, _, _, valid, delta, affinity_gain = values
            allowed = valid & (affinity_gain > 1e-12)
            if target_triangles is not None:
                assert current_triangles is not None
                current_error = abs(float(current_triangles) - target_triangles)
                new_error = np.abs(current_triangles + delta - target_triangles)
                allowed &= new_error <= current_error + 1e-12
            indices = np.where(allowed)[0]
            if indices.size == 0:
                continue
            idx = int(indices[np.argmax(affinity_gain[indices])])
            candidate = (float(affinity_gain[idx]), orientation, idx)
            if best is None or candidate[0] > best[0]:
                best = candidate
        if best is None:
            break
        _, orientation, idx = best
        values = orientations[orientation - 1]
        _, _, a, b, c, d, _, delta, _ = values
        aa, bb, cc, dd = int(a[idx]), int(b[idx]), int(c[idx]), int(d[idx])
        _apply_double_edge_swap(adjacency, aa, bb, cc, dd, orientation)
        if current_triangles is not None:
            current_triangles += int(delta[idx])
            if _triangle_count(adjacency) != current_triangles:
                raise RuntimeError("affinity swap triangle bookkeeping mismatch")
    return adjacency



def _hard_degree_strata(degrees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(degrees, dtype=np.float64)
    bucket_ids = np.full(values.shape, -1, dtype=np.int64)
    eligible = values >= 2.0
    active = np.zeros(4, dtype=np.bool_)
    if not np.any(eligible):
        return bucket_ids, active
    denominator = math.log1p(max(float(values.max()), 2.0))
    normalized = np.log1p(values[eligible]) / denominator
    buckets = np.floor(normalized * 4.0).astype(np.int64)
    buckets = np.clip(buckets, 0, 3)
    bucket_ids[eligible] = buckets
    active[np.unique(buckets)] = True
    return bucket_ids, active


def _triangle_participation(adjacency: np.ndarray) -> np.ndarray:
    matrix = adjacency.astype(np.int64, copy=False)
    common = matrix @ matrix
    return (np.sum(common * matrix, axis=1) // 2).astype(np.int64)


def _profile_from_triangle_participation(
    triangle_participation: np.ndarray,
    degrees: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    degrees = np.asarray(degrees, dtype=np.int64)
    bucket_ids, active = _hard_degree_strata(degrees)
    clustering = np.zeros(len(degrees), dtype=np.float64)
    eligible = degrees >= 2
    clustering[eligible] = (
        2.0 * triangle_participation[eligible]
        / (degrees[eligible] * (degrees[eligible] - 1.0))
    )
    profile = np.zeros(4, dtype=np.float64)
    for bucket in range(4):
        members = bucket_ids == bucket
        if np.any(members):
            profile[bucket] = float(np.mean(clustering[members]))
    return profile, active


def _hard_local_closure_profile(adjacency: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    adjacency = np.asarray(adjacency, dtype=np.bool_)
    degrees = adjacency.sum(axis=1).astype(np.int64)
    return _profile_from_triangle_participation(
        _triangle_participation(adjacency), degrees
    )


def _local_closure_error(
    profile: np.ndarray,
    target: np.ndarray,
    active_mask: np.ndarray,
) -> float:
    mask = np.asarray(active_mask, dtype=np.bool_)
    if mask.shape != (4,) or not np.any(mask):
        return 0.0
    return float(np.mean(np.abs(profile[mask] - target[mask])))


def _rows_after_removals(
    adjacency: np.ndarray,
    node: int,
    removed: tuple[tuple[int, int], tuple[int, int]],
) -> np.ndarray:
    row = adjacency[node].copy()
    for left, right in removed:
        if node == left:
            row[right] = False
        elif node == right:
            row[left] = False
    return row


def _sparse_swap_triangle_participation_delta(
    adjacency: np.ndarray,
    a: int,
    b: int,
    c: int,
    d: int,
    orientation: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact nonzero node triangle-participation deltas for one 2-switch.

    Unlike the v2.4 reference implementation this never allocates an O(n) integer
    delta vector.  Only the endpoints and common-neighbor nodes touched by the
    two removed / two inserted edges are materialized.
    """
    removed = ((a, b), (c, d))
    impact: dict[int, int] = {}

    def add(node: int, value: int) -> None:
        if value == 0:
            return
        next_value = impact.get(node, 0) + int(value)
        if next_value:
            impact[node] = next_value
        else:
            impact.pop(node, None)

    for left, right in removed:
        common = np.flatnonzero(adjacency[left] & adjacency[right])
        count = int(common.size)
        add(left, -count)
        add(right, -count)
        for node in common:
            add(int(node), -1)

    additions = ((a, c), (b, d)) if orientation == 1 else ((a, d), (b, c))
    for left, right in additions:
        common_mask = adjacency[left] & adjacency[right]
        # The bitwise expression already owns its buffer; clear only the
        # endpoints made absent by the two removals.
        for old_left, old_right in removed:
            if left == old_left:
                common_mask[old_right] = False
            elif left == old_right:
                common_mask[old_left] = False
            if right == old_left:
                common_mask[old_right] = False
            elif right == old_right:
                common_mask[old_left] = False
        common = np.flatnonzero(common_mask)
        count = int(common.size)
        add(left, count)
        add(right, count)
        for node in common:
            add(int(node), 1)

    if not impact:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    nodes = np.fromiter(sorted(impact), dtype=np.int64)
    deltas = np.fromiter((impact[int(node)] for node in nodes), dtype=np.int64)
    return nodes, deltas


def _local_profile_node_weights(
    degrees: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    bucket_ids, _ = _hard_degree_strata(degrees)
    bucket_sizes = np.bincount(
        bucket_ids[bucket_ids >= 0], minlength=4
    ).astype(np.float64)
    weights = np.zeros(len(degrees), dtype=np.float64)
    eligible = (degrees >= 2) & (bucket_ids >= 0)
    if np.any(eligible):
        buckets = bucket_ids[eligible]
        weights[eligible] = 2.0 / (
            degrees[eligible]
            * (degrees[eligible] - 1.0)
            * bucket_sizes[buckets]
        )
    return bucket_ids, weights


def _fast_swap_local_profile_delta(
    adjacency: np.ndarray,
    degrees: np.ndarray,
    a: int,
    b: int,
    c: int,
    d: int,
    orientation: int,
    *,
    bucket_ids: np.ndarray | None = None,
    node_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Exact degree-stratum profile delta using only locally affected nodes."""
    nodes, deltas = _sparse_swap_triangle_participation_delta(
        adjacency, a, b, c, d, orientation
    )
    if nodes.size == 0:
        return np.zeros(4, dtype=np.float64), 0
    if bucket_ids is None or node_weights is None:
        bucket_ids, node_weights = _local_profile_node_weights(degrees)
    node_buckets = bucket_ids[nodes]
    eligible = node_buckets >= 0
    if not np.any(eligible):
        return np.zeros(4, dtype=np.float64), int(deltas.sum())
    profile_delta = np.bincount(
        node_buckets[eligible],
        weights=deltas[eligible].astype(np.float64) * node_weights[nodes[eligible]],
        minlength=4,
    ).astype(np.float64)
    return profile_delta, int(deltas.sum())


def _swap_triangle_participation_delta(
    adjacency: np.ndarray,
    a: int, b: int, c: int, d: int, orientation: int,
) -> np.ndarray:
    """Compatibility wrapper returning the historical dense delta vector."""
    nodes, deltas = _sparse_swap_triangle_participation_delta(
        adjacency, a, b, c, d, orientation
    )
    dense = np.zeros(adjacency.shape[0], dtype=np.int64)
    dense[nodes] = deltas
    return dense


def _local_candidate_edges(
    adjacency: np.ndarray,
    probabilities: np.ndarray,
    *,
    candidate_edges: int,
) -> np.ndarray:
    edges = np.argwhere(np.triu(adjacency, k=1))
    if len(edges) <= candidate_edges:
        return edges
    common = _common_neighbor_counts(adjacency, edges[:, 0], edges[:, 1])
    affinity = probabilities[edges[:, 0], edges[:, 1]]
    degrees = adjacency.sum(axis=1)
    # Structural quantities and affinity are permutation-invariant edge keys.
    # Select from both triangle-rich and triangle-poor ends to allow relocation.
    structural = np.maximum(degrees[edges[:, 0]], degrees[edges[:, 1]])
    half = max(2, candidate_edges // 2)
    rich = np.lexsort((-structural, affinity, -common))[:half]
    poor = np.lexsort((structural, affinity, common))[: candidate_edges - half]
    chosen = np.unique(np.concatenate([rich, poor]))
    if len(chosen) < candidate_edges:
        chosen_set = set(chosen.tolist())
        remainder = [i for i in np.lexsort((affinity, -common)) if i not in chosen_set]
        chosen = np.concatenate([
            chosen,
            np.asarray(remainder[: candidate_edges - len(chosen)], dtype=np.int64),
        ])
    return edges[chosen[:candidate_edges]]


def _vectorized_local_swap_candidates(
    adjacency: np.ndarray,
    probabilities: np.ndarray,
    edges: np.ndarray,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    """Vectorize validity, triangle delta and affinity for all candidate pairs."""
    if len(edges) < 2:
        empty_i = np.empty(0, dtype=np.int64)
        empty_b = np.empty(0, dtype=np.bool_)
        empty_f = np.empty(0, dtype=np.float64)
        return (
            (empty_i, empty_i, empty_i, empty_i, empty_b, empty_i, empty_f),
            (empty_i, empty_i, empty_i, empty_i, empty_b, empty_i, empty_f),
        )
    common = _common_neighbor_counts(adjacency, edges[:, 0], edges[:, 1])
    scores = probabilities[edges[:, 0], edges[:, 1]]
    raw = _candidate_triangle_delta(adjacency, edges, common, scores, probabilities)
    output = []
    for values in raw:
        _, _, a, b, c, d, valid, triangle_delta, affinity_gain = values
        output.append((a, b, c, d, valid, triangle_delta, affinity_gain))
    return output[0], output[1]


def _candidate_canonical(
    probability_sums: np.ndarray,
    degrees: np.ndarray,
    a: int,
    b: int,
    c: int,
    d: int,
) -> tuple:
    return tuple(sorted((
        (float(probability_sums[a]), int(degrees[a])),
        (float(probability_sums[b]), int(degrees[b])),
        (float(probability_sums[c]), int(degrees[c])),
        (float(probability_sums[d]), int(degrees[d])),
    )))


def _best_neutral_local_closure_swap(
    adjacency: np.ndarray,
    probabilities: np.ndarray,
    triangle_participation: np.ndarray,
    degrees: np.ndarray,
    *,
    target_local_clustering: np.ndarray,
    active_mask: np.ndarray,
    candidate_edges: int,
) -> tuple[int, int, int, int, int, np.ndarray, np.ndarray, float] | None:
    current_profile, _ = _profile_from_triangle_participation(
        triangle_participation, degrees
    )
    current_error = _local_closure_error(
        current_profile, target_local_clustering, active_mask
    )
    edges = _local_candidate_edges(
        adjacency, probabilities, candidate_edges=candidate_edges
    )
    probability_sums = probabilities.sum(axis=1)
    bucket_ids, node_weights = _local_profile_node_weights(degrees)
    fast_candidates = []
    best_fast_improvement = -float("inf")
    for orientation, values in enumerate(
        _vectorized_local_swap_candidates(adjacency, probabilities, edges), start=1
    ):
        a_values, b_values, c_values, d_values, valid, triangle_delta, affinity_gain = values
        indices = np.where(valid & (triangle_delta == 0))[0]
        for idx in indices:
            a = int(a_values[idx]); b = int(b_values[idx])
            c = int(c_values[idx]); d = int(d_values[idx])
            profile_delta, participation_sum = _fast_swap_local_profile_delta(
                adjacency, degrees, a, b, c, d, orientation,
                bucket_ids=bucket_ids, node_weights=node_weights,
            )
            if participation_sum != 0:
                raise RuntimeError("triangle-neutral candidate has nonzero participation sum")
            fast_error = _local_closure_error(
                current_profile + profile_delta,
                target_local_clustering,
                active_mask,
            )
            fast_improvement = current_error - fast_error
            if fast_improvement <= 1e-12:
                continue
            canonical = _candidate_canonical(
                probability_sums, degrees, a, b, c, d
            )
            record = (
                float(fast_improvement), a, b, c, d, orientation,
                float(affinity_gain[idx]), canonical,
            )
            fast_candidates.append(record)
            best_fast_improvement = max(best_fast_improvement, float(fast_improvement))
    if not fast_candidates:
        return None

    # Reconcile floating-point ties with the historical dense evaluator.  This
    # preserves the reference deterministic choice while only re-evaluating a
    # tiny near-best shortlist exactly.
    best = None
    for record in fast_candidates:
        fast_improvement, a, b, c, d, orientation, affinity_gain, canonical = record
        if fast_improvement < best_fast_improvement - 1e-12:
            continue
        nodes, deltas = _sparse_swap_triangle_participation_delta(
            adjacency, a, b, c, d, orientation
        )
        next_participation = triangle_participation.copy()
        next_participation[nodes] += deltas
        exact_profile, _ = _profile_from_triangle_participation(
            next_participation, degrees
        )
        exact_error = _local_closure_error(
            exact_profile, target_local_clustering, active_mask
        )
        improvement = current_error - exact_error
        if improvement <= 1e-12:
            continue
        key = (float(improvement), float(affinity_gain), canonical)
        candidate = (
            key, a, b, c, d, orientation, nodes, deltas, float(exact_error)
        )
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None:
        return None
    _, a, b, c, d, orientation, nodes, deltas, exact_error = best
    return a, b, c, d, orientation, nodes, deltas, exact_error


def _enumerate_local_swaps_fast(
    adjacency: np.ndarray,
    probabilities: np.ndarray,
    triangle_participation: np.ndarray,
    degrees: np.ndarray,
    current_profile: np.ndarray,
    *,
    target_local_clustering: np.ndarray,
    active_mask: np.ndarray,
    candidate_edges: int,
) -> list[tuple[tuple, int, int, int, int, int, int, float, tuple]]:
    """Enumerate compact first-swap records with reference-exact ranking."""
    edges = _local_candidate_edges(
        adjacency, probabilities, candidate_edges=candidate_edges
    )
    probability_sums = probabilities.sum(axis=1)
    moves = []
    for orientation, values in enumerate(
        _vectorized_local_swap_candidates(adjacency, probabilities, edges), start=1
    ):
        a_values, b_values, c_values, d_values, valid, triangle_delta, affinity_gain = values
        for idx in np.where(valid)[0]:
            a = int(a_values[idx]); b = int(b_values[idx])
            c = int(c_values[idx]); d = int(d_values[idx])
            nodes, deltas = _sparse_swap_triangle_participation_delta(
                adjacency, a, b, c, d, orientation
            )
            participation_sum = int(deltas.sum())
            expected_sum = 3 * int(triangle_delta[idx])
            if participation_sum != expected_sum:
                raise RuntimeError("fast DCLR triangle-delta bookkeeping mismatch")
            next_participation = triangle_participation.copy()
            next_participation[nodes] += deltas
            next_profile, _ = _profile_from_triangle_participation(
                next_participation, degrees
            )
            next_error = _local_closure_error(
                next_profile, target_local_clustering, active_mask
            )
            canonical = _candidate_canonical(
                probability_sums, degrees, a, b, c, d
            )
            rank = (
                float(next_error),
                -float(affinity_gain[idx]),
                abs(int(triangle_delta[idx])),
                canonical,
            )
            moves.append((
                rank, a, b, c, d, orientation, int(triangle_delta[idx]),
                float(affinity_gain[idx]), canonical,
            ))
    return moves


def _best_balanced_compound_local_closure_swap(
    adjacency: np.ndarray,
    probabilities: np.ndarray,
    triangle_participation: np.ndarray,
    degrees: np.ndarray,
    *,
    target_local_clustering: np.ndarray,
    active_mask: np.ndarray,
    candidate_edges: int,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Exact bounded two-swap fallback with vectorized triangle pre-filtering."""
    current_profile, _ = _profile_from_triangle_participation(
        triangle_participation, degrees
    )
    current_error = _local_closure_error(
        current_profile, target_local_clustering, active_mask
    )
    first_candidates = _enumerate_local_swaps_fast(
        adjacency,
        probabilities,
        triangle_participation,
        degrees,
        current_profile,
        target_local_clustering=target_local_clustering,
        active_mask=active_mask,
        candidate_edges=candidate_edges,
    )
    first_candidates.sort(key=lambda value: value[0])
    first_limit = min(len(first_candidates), max(8, min(32, candidate_edges // 2)))
    original_triangles = _triangle_count(adjacency)
    original_degrees = adjacency.sum(axis=1).astype(np.int64)
    probability_sums = probabilities.sum(axis=1)
    bucket_ids, node_weights = _local_profile_node_weights(degrees)

    fast_best = -float("inf")
    shortlist = []
    for first in first_candidates[:first_limit]:
        _, a, b, c, d, orientation, first_triangle_delta, first_affinity, first_canonical = first
        intermediate = adjacency.copy()
        _apply_double_edge_swap(intermediate, a, b, c, d, orientation)
        first_nodes, first_deltas = _sparse_swap_triangle_participation_delta(
            adjacency, a, b, c, d, orientation
        )
        intermediate_participation = triangle_participation.copy()
        intermediate_participation[first_nodes] += first_deltas
        intermediate_profile, _ = _profile_from_triangle_participation(
            intermediate_participation, degrees
        )
        edges = _local_candidate_edges(
            intermediate, probabilities, candidate_edges=candidate_edges
        )
        for second_orientation, values in enumerate(
            _vectorized_local_swap_candidates(intermediate, probabilities, edges), start=1
        ):
            e_values, f_values, g_values, h_values, valid, triangle_delta, affinity_gain = values
            indices = np.where(valid & (triangle_delta == -first_triangle_delta))[0]
            for idx in indices:
                e = int(e_values[idx]); f = int(f_values[idx])
                g = int(g_values[idx]); h = int(h_values[idx])
                second_profile_delta, participation_sum = _fast_swap_local_profile_delta(
                    intermediate, degrees, e, f, g, h, second_orientation,
                    bucket_ids=bucket_ids, node_weights=node_weights,
                )
                if participation_sum != 3 * int(triangle_delta[idx]):
                    raise RuntimeError("compound fast DCLR bookkeeping mismatch")
                fast_error = _local_closure_error(
                    intermediate_profile + second_profile_delta,
                    target_local_clustering,
                    active_mask,
                )
                fast_improvement = current_error - fast_error
                if fast_improvement <= 1e-12:
                    continue
                second_canonical = _candidate_canonical(
                    probability_sums, degrees, e, f, g, h
                )
                total_affinity = first_affinity + float(affinity_gain[idx])
                canonical = (first_canonical, second_canonical)
                record = (
                    float(fast_improvement), float(total_affinity), canonical,
                    a, b, c, d, orientation,
                    e, f, g, h, second_orientation,
                )
                if fast_improvement > fast_best + 1e-12:
                    fast_best = float(fast_improvement)
                    shortlist = [record]
                elif fast_improvement >= fast_best - 1e-12:
                    shortlist.append(record)

    if not shortlist:
        return None

    # Reference-exact final tie reconciliation.  Only the near-best candidates
    # are materialized, so deterministic v2.4 behavior is retained without the
    # old O(candidate_pairs * n) work for every second move.
    best = None
    for record in shortlist:
        _, total_affinity, canonical, a, b, c, d, orientation, e, f, g, h, second_orientation = record
        final = adjacency.copy()
        _apply_double_edge_swap(final, a, b, c, d, orientation)
        _apply_double_edge_swap(final, e, f, g, h, second_orientation)
        if not np.array_equal(final.sum(axis=1).astype(np.int64), original_degrees):
            raise RuntimeError("compound DCLR changed degree sequence")
        if _triangle_count(final) != original_triangles:
            raise RuntimeError("compound DCLR changed total triangle count")
        exact_final = _triangle_participation(final)
        exact_profile, _ = _profile_from_triangle_participation(exact_final, degrees)
        exact_error = _local_closure_error(
            exact_profile, target_local_clustering, active_mask
        )
        improvement = current_error - exact_error
        if improvement <= 1e-12:
            continue
        key = (float(improvement), float(total_affinity), canonical)
        candidate = (key, final, exact_final, float(exact_error))
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None:
        return None
    _, final, exact_final, exact_error = best
    return final, exact_final, exact_error



def _distributional_bin_centers_np() -> np.ndarray:
    edges = np.asarray(DISTRIBUTIONAL_CLOSURE_BIN_EDGES, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    centers[0] = 0.0
    return centers


def _distributional_histogram_from_triangle_participation(
    triangle_participation: np.ndarray,
    degrees: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    degrees = np.asarray(degrees, dtype=np.int64)
    bucket_ids, active = _hard_degree_strata(degrees)
    clustering = np.zeros(len(degrees), dtype=np.float64)
    eligible = degrees >= 2
    clustering[eligible] = (
        2.0 * np.asarray(triangle_participation, dtype=np.float64)[eligible]
        / (degrees[eligible] * (degrees[eligible] - 1.0))
    )
    edges = np.asarray(DISTRIBUTIONAL_CLOSURE_BIN_EDGES, dtype=np.float64)
    histogram = np.zeros((4, 8), dtype=np.float64)
    for bucket in range(4):
        members = bucket_ids == bucket
        count = int(np.sum(members))
        if count == 0:
            continue
        bins = np.searchsorted(edges[1:-1], np.clip(clustering[members], 0.0, 1.0), side="left")
        histogram[bucket] = np.bincount(bins, minlength=8).astype(np.float64) / float(count)
    return histogram, active


def _hard_distributional_local_closure_histogram(
    adjacency: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    adjacency = np.asarray(adjacency, dtype=np.bool_)
    degrees = adjacency.sum(axis=1).astype(np.int64)
    return _distributional_histogram_from_triangle_participation(
        _triangle_participation(adjacency), degrees
    )


def _distributional_local_closure_error(
    histogram: np.ndarray,
    target_histogram: np.ndarray,
    active_mask: np.ndarray,
) -> float:
    histogram = np.asarray(histogram, dtype=np.float64)
    target = np.asarray(target_histogram, dtype=np.float64)
    mask = np.asarray(active_mask, dtype=np.bool_)
    if histogram.shape != (4, 8) or target.shape != (4, 8) or mask.shape != (4,):
        raise ValueError("distributional local-closure histogram/mask have invalid shape")
    if not np.any(mask):
        return 0.0
    centers = _distributional_bin_centers_np()
    gaps = np.diff(centers)
    cdf_gap = np.abs(
        np.cumsum(histogram, axis=1)[:, :-1]
        - np.cumsum(target, axis=1)[:, :-1]
    )
    per_bucket = np.sum(cdf_gap * gaps[None, :], axis=1)
    return float(np.mean(per_bucket[mask]))


def _distributional_histogram_delta_from_sparse_participation(
    triangle_participation: np.ndarray,
    degrees: np.ndarray,
    nodes: np.ndarray,
    deltas: np.ndarray,
    *,
    bucket_ids: np.ndarray | None = None,
    bucket_sizes: np.ndarray | None = None,
) -> np.ndarray:
    degrees = np.asarray(degrees, dtype=np.int64)
    if bucket_ids is None:
        bucket_ids, _ = _hard_degree_strata(degrees)
    if bucket_sizes is None:
        bucket_sizes = np.bincount(bucket_ids[bucket_ids >= 0], minlength=4).astype(np.float64)
    edges = np.asarray(DISTRIBUTIONAL_CLOSURE_BIN_EDGES, dtype=np.float64)
    delta_histogram = np.zeros((4, 8), dtype=np.float64)
    for node, delta in zip(nodes.tolist(), deltas.tolist(), strict=True):
        bucket = int(bucket_ids[node])
        if bucket < 0 or bucket_sizes[bucket] <= 0.0 or degrees[node] < 2:
            continue
        denominator = float(degrees[node] * (degrees[node] - 1))
        old_value = 2.0 * float(triangle_participation[node]) / denominator
        new_value = 2.0 * float(triangle_participation[node] + delta) / denominator
        old_bin = int(np.searchsorted(edges[1:-1], np.clip(old_value, 0.0, 1.0), side="left"))
        new_bin = int(np.searchsorted(edges[1:-1], np.clip(new_value, 0.0, 1.0), side="left"))
        if old_bin != new_bin:
            weight = 1.0 / float(bucket_sizes[bucket])
            delta_histogram[bucket, old_bin] -= weight
            delta_histogram[bucket, new_bin] += weight
    return delta_histogram


def _best_neutral_distributional_local_closure_swap(
    adjacency: np.ndarray,
    probabilities: np.ndarray,
    triangle_participation: np.ndarray,
    degrees: np.ndarray,
    *,
    target_histogram: np.ndarray,
    active_mask: np.ndarray,
    candidate_edges: int,
):
    current_histogram, _ = _distributional_histogram_from_triangle_participation(
        triangle_participation, degrees
    )
    current_error = _distributional_local_closure_error(
        current_histogram, target_histogram, active_mask
    )
    edges = _local_candidate_edges(adjacency, probabilities, candidate_edges=candidate_edges)
    probability_sums = probabilities.sum(axis=1)
    bucket_ids, _ = _hard_degree_strata(degrees)
    bucket_sizes = np.bincount(bucket_ids[bucket_ids >= 0], minlength=4).astype(np.float64)
    best = None
    for orientation, values in enumerate(
        _vectorized_local_swap_candidates(adjacency, probabilities, edges), start=1
    ):
        a_values, b_values, c_values, d_values, valid, triangle_delta, affinity_gain = values
        for idx in np.where(valid & (triangle_delta == 0))[0]:
            a = int(a_values[idx]); b = int(b_values[idx]); c = int(c_values[idx]); d = int(d_values[idx])
            nodes, deltas = _sparse_swap_triangle_participation_delta(adjacency, a, b, c, d, orientation)
            if int(deltas.sum()) != 0:
                raise RuntimeError("distributional neutral swap changed triangle participation sum")
            hist_delta = _distributional_histogram_delta_from_sparse_participation(
                triangle_participation, degrees, nodes, deltas,
                bucket_ids=bucket_ids, bucket_sizes=bucket_sizes,
            )
            next_error = _distributional_local_closure_error(
                current_histogram + hist_delta, target_histogram, active_mask
            )
            improvement = current_error - next_error
            if improvement <= 1e-12:
                continue
            canonical = _candidate_canonical(probability_sums, degrees, a, b, c, d)
            key = (float(improvement), float(affinity_gain[idx]), canonical)
            candidate = (key, a, b, c, d, orientation, nodes, deltas, float(next_error))
            if best is None or candidate[0] > best[0]:
                best = candidate
    if best is None:
        return None
    _, a, b, c, d, orientation, nodes, deltas, next_error = best
    return a, b, c, d, orientation, nodes, deltas, next_error


def _best_balanced_compound_distributional_local_closure_swap(
    adjacency: np.ndarray,
    probabilities: np.ndarray,
    triangle_participation: np.ndarray,
    degrees: np.ndarray,
    *,
    target_histogram: np.ndarray,
    active_mask: np.ndarray,
    candidate_edges: int,
):
    current_histogram, _ = _distributional_histogram_from_triangle_participation(
        triangle_participation, degrees
    )
    current_error = _distributional_local_closure_error(current_histogram, target_histogram, active_mask)
    edges = _local_candidate_edges(adjacency, probabilities, candidate_edges=candidate_edges)
    probability_sums = probabilities.sum(axis=1)
    first_records = []
    for orientation, values in enumerate(
        _vectorized_local_swap_candidates(adjacency, probabilities, edges), start=1
    ):
        a_values, b_values, c_values, d_values, valid, triangle_delta, affinity_gain = values
        for idx in np.where(valid)[0]:
            a = int(a_values[idx]); b = int(b_values[idx]); c = int(c_values[idx]); d = int(d_values[idx])
            canonical = _candidate_canonical(probability_sums, degrees, a, b, c, d)
            first_records.append((
                abs(int(triangle_delta[idx])), -float(affinity_gain[idx]), canonical,
                a, b, c, d, orientation, int(triangle_delta[idx]), float(affinity_gain[idx]),
            ))
    first_records.sort(key=lambda value: value[:3])
    first_limit = min(len(first_records), max(8, min(32, candidate_edges // 2)))
    original_degrees = adjacency.sum(axis=1).astype(np.int64)
    original_triangles = _triangle_count(adjacency)
    bucket_ids, _ = _hard_degree_strata(degrees)
    bucket_sizes = np.bincount(bucket_ids[bucket_ids >= 0], minlength=4).astype(np.float64)
    best = None
    for first in first_records[:first_limit]:
        _, _, first_canonical, a, b, c, d, orientation, first_triangle_delta, first_affinity = first
        intermediate = adjacency.copy()
        _apply_double_edge_swap(intermediate, a, b, c, d, orientation)
        first_nodes, first_deltas = _sparse_swap_triangle_participation_delta(adjacency, a, b, c, d, orientation)
        intermediate_participation = triangle_participation.copy()
        intermediate_participation[first_nodes] += first_deltas
        first_hist_delta = _distributional_histogram_delta_from_sparse_participation(
            triangle_participation, degrees, first_nodes, first_deltas,
            bucket_ids=bucket_ids, bucket_sizes=bucket_sizes,
        )
        intermediate_histogram = current_histogram + first_hist_delta
        second_edges = _local_candidate_edges(intermediate, probabilities, candidate_edges=candidate_edges)
        for second_orientation, values in enumerate(
            _vectorized_local_swap_candidates(intermediate, probabilities, second_edges), start=1
        ):
            e_values, f_values, g_values, h_values, valid, triangle_delta, affinity_gain = values
            for idx in np.where(valid & (triangle_delta == -first_triangle_delta))[0]:
                e = int(e_values[idx]); f = int(f_values[idx]); g = int(g_values[idx]); h = int(h_values[idx])
                second_nodes, second_deltas = _sparse_swap_triangle_participation_delta(
                    intermediate, e, f, g, h, second_orientation
                )
                second_hist_delta = _distributional_histogram_delta_from_sparse_participation(
                    intermediate_participation, degrees, second_nodes, second_deltas,
                    bucket_ids=bucket_ids, bucket_sizes=bucket_sizes,
                )
                next_error = _distributional_local_closure_error(
                    intermediate_histogram + second_hist_delta, target_histogram, active_mask
                )
                improvement = current_error - next_error
                if improvement <= 1e-12:
                    continue
                second_canonical = _candidate_canonical(probability_sums, degrees, e, f, g, h)
                key = (float(improvement), first_affinity + float(affinity_gain[idx]), (first_canonical, second_canonical))
                candidate = (
                    key, a, b, c, d, orientation, e, f, g, h, second_orientation, float(next_error)
                )
                if best is None or candidate[0] > best[0]:
                    best = candidate
    if best is None:
        return None
    _, a, b, c, d, orientation, e, f, g, h, second_orientation, _ = best
    final = adjacency.copy()
    _apply_double_edge_swap(final, a, b, c, d, orientation)
    _apply_double_edge_swap(final, e, f, g, h, second_orientation)
    if not np.array_equal(final.sum(axis=1).astype(np.int64), original_degrees):
        raise RuntimeError("compound distributional DCLR changed degree sequence")
    if _triangle_count(final) != original_triangles:
        raise RuntimeError("compound distributional DCLR changed total triangle count")
    exact_participation = _triangle_participation(final)
    exact_histogram, _ = _distributional_histogram_from_triangle_participation(exact_participation, degrees)
    exact_error = _distributional_local_closure_error(exact_histogram, target_histogram, active_mask)
    if exact_error >= current_error - 1e-12:
        return None
    return final, exact_participation, float(exact_error)


def _degree_preserving_distributional_local_closure_redistribution(
    adjacency: np.ndarray,
    probabilities: np.ndarray,
    *,
    target_histogram: np.ndarray,
    active_mask: np.ndarray,
    rounds: int,
    candidate_edges: int,
) -> tuple[np.ndarray, int, float]:
    adjacency = np.asarray(adjacency, dtype=np.bool_).copy()
    probabilities = np.asarray(probabilities, dtype=np.float64)
    target = np.asarray(target_histogram, dtype=np.float64)
    mask = np.asarray(active_mask, dtype=np.bool_)
    if target.shape != (4, 8) or mask.shape != (4,):
        raise ValueError("distributional local-closure target/mask have invalid shape")
    if not np.isfinite(target).all() or np.any(target < 0.0):
        raise ValueError("distributional local-closure target must be finite and nonnegative")
    degrees = adjacency.sum(axis=1).astype(np.int64)
    original_degrees = degrees.copy()
    original_triangles = _triangle_count(adjacency)
    participation = _triangle_participation(adjacency)
    histogram, _ = _distributional_histogram_from_triangle_participation(participation, degrees)
    error = _distributional_local_closure_error(histogram, target, mask)
    steps = 0
    while steps < rounds:
        selected = _best_neutral_distributional_local_closure_swap(
            adjacency, probabilities, participation, degrees,
            target_histogram=target, active_mask=mask, candidate_edges=candidate_edges,
        )
        if selected is not None:
            a, b, c, d, orientation, nodes, deltas, next_error = selected
            _apply_double_edge_swap(adjacency, a, b, c, d, orientation)
            participation[nodes] += deltas
            consumed = 1
        elif steps + 2 <= rounds:
            compound = _best_balanced_compound_distributional_local_closure_swap(
                adjacency, probabilities, participation, degrees,
                target_histogram=target, active_mask=mask, candidate_edges=candidate_edges,
            )
            if compound is None:
                break
            adjacency, participation, next_error = compound
            consumed = 2
        else:
            break
        if not np.array_equal(adjacency.sum(axis=1).astype(np.int64), original_degrees):
            raise RuntimeError("distributional DCLR changed the degree sequence")
        if _triangle_count(adjacency) != original_triangles:
            raise RuntimeError("distributional DCLR changed total triangle count")
        exact_participation = _triangle_participation(adjacency)
        if not np.array_equal(exact_participation, participation):
            raise RuntimeError("distributional DCLR triangle bookkeeping mismatch")
        if next_error >= error - 1e-12:
            raise RuntimeError("distributional DCLR did not strictly improve CDF error")
        error = float(next_error)
        steps += consumed
    return adjacency, steps, error

def _degree_preserving_local_closure_redistribution(
    adjacency: np.ndarray,
    probabilities: np.ndarray,
    *,
    target_local_clustering: np.ndarray,
    active_mask: np.ndarray,
    rounds: int,
    candidate_edges: int,
) -> tuple[np.ndarray, int, float]:
    adjacency = np.asarray(adjacency, dtype=np.bool_).copy()
    probabilities = np.asarray(probabilities, dtype=np.float64)
    target = np.asarray(target_local_clustering, dtype=np.float64)
    mask = np.asarray(active_mask, dtype=np.bool_)
    if target.shape != (4,) or mask.shape != (4,):
        raise ValueError("local-closure target and mask must have shape [4]")
    if not np.isfinite(target).all() or np.any((target < 0.0) | (target > 1.0)):
        raise ValueError("local-closure target must be finite in [0,1]")
    degrees = adjacency.sum(axis=1).astype(np.int64)
    original_degrees = degrees.copy()
    original_triangles = _triangle_count(adjacency)
    triangle_participation = _triangle_participation(adjacency)
    profile, _ = _profile_from_triangle_participation(triangle_participation, degrees)
    error = _local_closure_error(profile, target, mask)
    steps = 0
    while steps < rounds:
        selected = _best_neutral_local_closure_swap(
            adjacency, probabilities, triangle_participation, degrees,
            target_local_clustering=target, active_mask=mask,
            candidate_edges=candidate_edges,
        )
        if selected is not None:
            a, b, c, d, orientation, nodes, deltas, next_error = selected
            _apply_double_edge_swap(adjacency, a, b, c, d, orientation)
            triangle_participation[nodes] += deltas
            consumed_steps = 1
        elif steps + 2 <= rounds:
            compound = _best_balanced_compound_local_closure_swap(
                adjacency, probabilities, triangle_participation, degrees,
                target_local_clustering=target, active_mask=mask,
                candidate_edges=candidate_edges,
            )
            if compound is None:
                break
            adjacency, triangle_participation, next_error = compound
            consumed_steps = 2
        else:
            break
        if not np.array_equal(adjacency.sum(axis=1).astype(np.int64), original_degrees):
            raise RuntimeError("DCLR redistribution changed the degree sequence")
        if _triangle_count(adjacency) != original_triangles:
            raise RuntimeError("DCLR redistribution changed total triangle count")
        exact_participation = _triangle_participation(adjacency)
        if not np.array_equal(exact_participation, triangle_participation):
            raise RuntimeError("DCLR triangle-participation bookkeeping mismatch")
        if next_error >= error - 1e-12:
            raise RuntimeError("DCLR swap did not strictly improve local closure")
        error = next_error
        steps += consumed_steps
    return adjacency, steps, float(error)

def _triangle_count(adjacency: np.ndarray) -> int:
    matrix = adjacency.astype(np.int64, copy=False)
    return int(np.sum((matrix @ matrix) * matrix) // 6)


def _transitivity_from_triangle_count(degrees: np.ndarray, triangles: int) -> float:
    wedges = float(np.sum(degrees * (degrees - 1) / 2.0))
    if wedges <= 0.0:
        return 0.0
    return float(3.0 * triangles / wedges)


def _target_triangle_count(degrees: np.ndarray, target_transitivity: float) -> float:
    wedges = float(np.sum(degrees * (degrees - 1) / 2.0))
    if wedges <= 0.0:
        return 0.0
    return float(np.clip(target_transitivity, 0.0, 1.0) * wedges / 3.0)


def _common_neighbor_counts(
    adjacency: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    return np.logical_and(adjacency[left], adjacency[right]).sum(axis=1).astype(np.int64)


def _candidate_triangle_delta(
    adjacency: np.ndarray,
    chosen: np.ndarray,
    chosen_common: np.ndarray,
    chosen_scores: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    left, right = np.triu_indices(len(chosen), k=1)
    e1 = chosen[left]
    e2 = chosen[right]
    a, b = e1[:, 0], e1[:, 1]
    c, d = e2[:, 0], e2[:, 1]
    distinct = (a != c) & (a != d) & (b != c) & (b != d)
    destroyed = chosen_common[left] + chosen_common[right]
    old_affinity = chosen_scores[left] + chosen_scores[right]

    valid1 = distinct & (~adjacency[a, c]) & (~adjacency[b, d])
    create_ac = (
        _common_neighbor_counts(adjacency, a, c)
        - adjacency[c, b].astype(np.int64)
        - adjacency[a, d].astype(np.int64)
    )
    create_bd = (
        _common_neighbor_counts(adjacency, b, d)
        - adjacency[d, a].astype(np.int64)
        - adjacency[b, c].astype(np.int64)
    )
    delta1 = -destroyed + create_ac + create_bd
    affinity1 = probabilities[a, c] + probabilities[b, d] - old_affinity

    valid2 = distinct & (~adjacency[a, d]) & (~adjacency[b, c])
    create_ad = (
        _common_neighbor_counts(adjacency, a, d)
        - adjacency[d, b].astype(np.int64)
        - adjacency[a, c].astype(np.int64)
    )
    create_bc = (
        _common_neighbor_counts(adjacency, b, c)
        - adjacency[c, a].astype(np.int64)
        - adjacency[b, d].astype(np.int64)
    )
    delta2 = -destroyed + create_ad + create_bc
    affinity2 = probabilities[a, d] + probabilities[b, c] - old_affinity

    shared = (left, right, a, b, c, d)
    return shared + (valid1, delta1, affinity1), shared + (valid2, delta2, affinity2)


def _select_best_triangle_improving_swap(
    adjacency: np.ndarray,
    probabilities: np.ndarray,
    *,
    current_triangles: int,
    target_triangles: float,
    candidate_edges: int,
) -> tuple[int, int, int, int, int] | None:
    edges = np.argwhere(np.triu(adjacency, k=1))
    if len(edges) < 2:
        return None
    common = _common_neighbor_counts(adjacency, edges[:, 0], edges[:, 1])
    affinity = probabilities[edges[:, 0], edges[:, 1]]
    if len(edges) > candidate_edges:
        if current_triangles > target_triangles:
            order = np.lexsort((affinity, -common))[:candidate_edges]
        else:
            order = np.lexsort((affinity, common))[:candidate_edges]
        chosen = edges[order]
        chosen_common = common[order]
        chosen_scores = affinity[order]
    else:
        chosen = edges
        chosen_common = common
        chosen_scores = affinity

    if len(chosen) < 2:
        return None
    orientations = _candidate_triangle_delta(
        adjacency, chosen, chosen_common, chosen_scores, probabilities
    )
    current_error = abs(float(current_triangles) - float(target_triangles))
    best: tuple[tuple[float, float, float], int, int, int, int, int] | None = None
    for orientation, values in enumerate(orientations, start=1):
        _, _, a, b, c, d, valid, delta, affinity_gain = values
        new_error = np.abs(current_triangles + delta - target_triangles)
        improvement = current_error - new_error
        indices = np.where(valid & (improvement > 1e-12))[0]
        if indices.size == 0:
            continue
        # Primary: reduce triangle/transitivity error. Secondary: retain neural
        # affinity. Tertiary: prefer the smaller structural jump when equally good.
        ranked = indices[np.lexsort((np.abs(delta[indices]), -affinity_gain[indices], -improvement[indices]))]
        idx = int(ranked[0])
        key = (
            float(improvement[idx]),
            float(affinity_gain[idx]),
            -float(abs(delta[idx])),
        )
        candidate = (
            key,
            int(a[idx]),
            int(b[idx]),
            int(c[idx]),
            int(d[idx]),
            orientation,
        )
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None:
        return None
    _, a, b, c, d, orientation = best
    # Recompute exact delta for the selected swap after the vectorized ranking.
    destroyed = int(np.logical_and(adjacency[a], adjacency[b]).sum())
    destroyed += int(np.logical_and(adjacency[c], adjacency[d]).sum())
    if orientation == 1:
        create1 = int(np.logical_and(adjacency[a], adjacency[c]).sum())
        create1 -= int(adjacency[c, b]) + int(adjacency[a, d])
        create2 = int(np.logical_and(adjacency[b], adjacency[d]).sum())
        create2 -= int(adjacency[d, a]) + int(adjacency[b, c])
    else:
        create1 = int(np.logical_and(adjacency[a], adjacency[d]).sum())
        create1 -= int(adjacency[d, b]) + int(adjacency[a, c])
        create2 = int(np.logical_and(adjacency[b], adjacency[c]).sum())
        create2 -= int(adjacency[c, a]) + int(adjacency[b, d])
    return a, b, c, d, orientation, -destroyed + create1 + create2


def _apply_double_edge_swap(
    adjacency: np.ndarray,
    a: int,
    b: int,
    c: int,
    d: int,
    orientation: int,
) -> None:
    adjacency[a, b] = adjacency[b, a] = False
    adjacency[c, d] = adjacency[d, c] = False
    if orientation == 1:
        adjacency[a, c] = adjacency[c, a] = True
        adjacency[b, d] = adjacency[d, b] = True
    else:
        adjacency[a, d] = adjacency[d, a] = True
        adjacency[b, c] = adjacency[c, b] = True


def _degree_preserving_triangle_target_swaps(
    adjacency: np.ndarray,
    probabilities: np.ndarray,
    *,
    target_transitivity: float,
    rounds: int,
    candidate_edges: int,
) -> tuple[np.ndarray, int, float, int]:
    adjacency = adjacency.copy()
    degrees = adjacency.sum(axis=1).astype(np.int64)
    target_triangles = _target_triangle_count(degrees, target_transitivity)
    triangles = _triangle_count(adjacency)
    steps = 0
    for _ in range(rounds):
        selected = _select_best_triangle_improving_swap(
            adjacency,
            probabilities,
            current_triangles=triangles,
            target_triangles=target_triangles,
            candidate_edges=candidate_edges,
        )
        if selected is None:
            break
        a, b, c, d, orientation, delta = selected
        previous_error = abs(float(triangles) - target_triangles)
        _apply_double_edge_swap(adjacency, a, b, c, d, orientation)
        triangles += int(delta)
        actual = _triangle_count(adjacency)
        if actual != triangles:
            raise RuntimeError("triangle-aware swap delta bookkeeping mismatch")
        if abs(float(triangles) - target_triangles) >= previous_error - 1e-12:
            raise RuntimeError("triangle-aware swap did not strictly improve its target")
        steps += 1
    return adjacency, triangles, target_triangles, steps


def _adjacency_from_ordered_graph(graph: nx.Graph, order: list[int]) -> np.ndarray:
    n = len(order)
    adjacency = np.zeros((n, n), dtype=np.bool_)
    for left, right in graph.edges():
        u, v = order[int(left)], order[int(right)]
        adjacency[u, v] = adjacency[v, u] = True
    return adjacency


def _canonical_random_seed(
    probabilities: Tensor,
    ordered_degrees: list[int],
    order: list[int],
) -> int:
    canonical = probabilities.detach().to(device="cpu", dtype=torch.float64)
    canonical = canonical[order][:, order].contiguous().numpy()
    digest = sha256()
    digest.update(np.asarray(ordered_degrees, dtype=np.int16).tobytes())
    digest.update(canonical.tobytes())
    return int.from_bytes(digest.digest()[:8], "little") % (2**32 - 1)


def _affinity_score(adjacency: np.ndarray, probabilities: np.ndarray) -> float:
    return float(np.sum(np.triu(adjacency, k=1) * probabilities))


def _clustering_bracket_initialization(
    probabilities: Tensor,
    degrees: list[int],
    order: list[int],
    *,
    target_transitivity: float,
) -> np.ndarray:
    ordered_degrees = [degrees[index] for index in order]
    high_graph = nx.havel_hakimi_graph(ordered_degrees, create_using=nx.Graph)
    high = _adjacency_from_ordered_graph(high_graph, order)

    random_seed = _canonical_random_seed(probabilities, ordered_degrees, order)
    try:
        low_graph = nx.random_degree_sequence_graph(
            ordered_degrees,
            seed=random_seed,
            tries=100,
        )
        low = _adjacency_from_ordered_graph(low_graph, order)
    except nx.NetworkXException:
        low = high.copy()

    degrees_np = np.asarray(degrees, dtype=np.int64)
    high_t = _transitivity_from_triangle_count(degrees_np, _triangle_count(high))
    low_t = _transitivity_from_triangle_count(degrees_np, _triangle_count(low))
    high_error = abs(high_t - target_transitivity)
    low_error = abs(low_t - target_transitivity)
    if low_error < high_error - 1e-12:
        return low
    if high_error < low_error - 1e-12:
        return high

    probabilities_np = probabilities.detach().to(device="cpu", dtype=torch.float64).numpy()
    return low if _affinity_score(low, probabilities_np) >= _affinity_score(high, probabilities_np) else high

def _affinity_havel_hakimi(
    probabilities: Tensor,
    degrees: list[int],
    signatures: list[tuple[float, float, float, float]],
    *,
    mode: str,
    target_transitivity: float | None,
    triangle_swap_rounds: int,
    triangle_candidate_edges: int,
    swap_rounds: int,
    swap_candidate_edges: int,
) -> tuple[Tensor, float, int, float, int]:
    if not nx.is_graphical(degrees, method="eg"):
        raise ValueError("degree sequence must be graphical before realization")
    order = sorted(
        range(len(degrees)),
        key=lambda i: (-degrees[i], -signatures[i][0], -signatures[i][1], -signatures[i][2], -signatures[i][3]),
    )
    if mode in {
        "degree_clustering_feasible",
        "degree_clustering_dclr_feasible",
        "degree_clustering_distributional_dclr_feasible",
    }:
        if target_transitivity is None or not math.isfinite(target_transitivity):
            raise ValueError("degree_clustering_feasible requires finite target_transitivity")
        adjacency = _clustering_bracket_initialization(
            probabilities, degrees, order, target_transitivity=target_transitivity
        )
    else:
        ordered_degrees = [degrees[index] for index in order]
        graph = nx.havel_hakimi_graph(ordered_degrees, create_using=nx.Graph)
        adjacency = _adjacency_from_ordered_graph(graph, order)
    probabilities_np = probabilities.detach().to(device="cpu", dtype=torch.float64).numpy()

    triangle_steps = 0
    target_triangles = float("nan")
    if mode in {
        "degree_clustering_feasible",
        "degree_clustering_dclr_feasible",
        "degree_clustering_distributional_dclr_feasible",
    }:
        assert target_transitivity is not None
        adjacency, triangles, target_triangles, triangle_steps = _degree_preserving_triangle_target_swaps(
            adjacency,
            probabilities_np,
            target_transitivity=target_transitivity,
            rounds=triangle_swap_rounds,
            candidate_edges=triangle_candidate_edges,
        )
        adjacency = _degree_preserving_affinity_swaps(
            adjacency,
            probabilities_np,
            rounds=swap_rounds,
            candidate_edges=swap_candidate_edges,
            target_triangles=target_triangles,
        )
    else:
        adjacency = _degree_preserving_affinity_swaps(
            adjacency,
            probabilities_np,
            rounds=swap_rounds,
            candidate_edges=swap_candidate_edges,
        )
        triangles = _triangle_count(adjacency)

    realized = adjacency.sum(axis=1).astype(np.int64).tolist()
    if realized != degrees:
        raise RuntimeError("hard realization failed to preserve the integer degree sequence")
    degrees_np = np.asarray(degrees, dtype=np.int64)
    realized_transitivity = _transitivity_from_triangle_count(degrees_np, _triangle_count(adjacency))
    return (
        torch.from_numpy(adjacency),
        realized_transitivity,
        _triangle_count(adjacency),
        target_triangles,
        triangle_steps,
    )


class FeasibleHardProjection(nn.Module):
    def __init__(self, config: HardProjectionConfig | None = None) -> None:
        super().__init__()
        self.config = config or HardProjectionConfig()

    def forward(
        self,
        probabilities: Tensor,
        target_degrees: Tensor,
        node_mask: Tensor,
        *,
        target_transitivity: Tensor | None = None,
        target_local_clustering: Tensor | None = None,
        local_closure_active_mask: Tensor | None = None,
        target_distributional_local_clustering: Tensor | None = None,
        distributional_local_closure_active_mask: Tensor | None = None,
        apply_local_closure_redistribution: bool = True,
    ) -> HardProjectionResult:
        _validate(probabilities, target_degrees, node_mask)
        batch, nodes, _ = probabilities.shape
        if target_transitivity is not None:
            if (
                target_transitivity.shape != (batch,)
                or not target_transitivity.is_floating_point()
                or target_transitivity.device != probabilities.device
                or target_transitivity.dtype != probabilities.dtype
                or not torch.isfinite(target_transitivity).all()
                or torch.any((target_transitivity < 0.0) | (target_transitivity > 1.0))
            ):
                raise ValueError(
                    "target_transitivity must be finite in [0,1] with shape [B], shared dtype/device"
                )
        if self.config.mode in {
            "degree_clustering_feasible",
            "degree_clustering_dclr_feasible",
            "degree_clustering_distributional_dclr_feasible",
        } and target_transitivity is None:
            raise ValueError("degree-clustering feasible modes require target_transitivity")
        if (target_local_clustering is None) != (local_closure_active_mask is None):
            raise ValueError("local-closure target and active mask must be supplied together")
        if target_local_clustering is not None:
            if (
                target_local_clustering.shape != (batch, 4)
                or not target_local_clustering.is_floating_point()
                or target_local_clustering.device != probabilities.device
                or target_local_clustering.dtype != probabilities.dtype
                or not torch.isfinite(target_local_clustering).all()
                or torch.any((target_local_clustering < 0.0) | (target_local_clustering > 1.0))
            ):
                raise ValueError("target_local_clustering must be finite in [0,1] with shape [B,4]")
            assert local_closure_active_mask is not None
            if (
                local_closure_active_mask.shape != (batch, 4)
                or local_closure_active_mask.dtype is not torch.bool
                or local_closure_active_mask.device != probabilities.device
            ):
                raise ValueError("local_closure_active_mask must be boolean with shape [B,4]")
        if self.config.mode == "degree_clustering_dclr_feasible" and target_local_clustering is None:
            raise ValueError("degree_clustering_dclr_feasible requires local-closure targets")
        if (target_distributional_local_clustering is None) != (distributional_local_closure_active_mask is None):
            raise ValueError("distributional local-closure target and active mask must be supplied together")
        if target_distributional_local_clustering is not None:
            if (
                target_distributional_local_clustering.shape != (batch, 4, 8)
                or not target_distributional_local_clustering.is_floating_point()
                or target_distributional_local_clustering.device != probabilities.device
                or target_distributional_local_clustering.dtype != probabilities.dtype
                or not torch.isfinite(target_distributional_local_clustering).all()
                or torch.any(target_distributional_local_clustering < 0.0)
            ):
                raise ValueError(
                    "target_distributional_local_clustering must be finite/nonnegative with shape [B,4,8]"
                )
            assert distributional_local_closure_active_mask is not None
            if (
                distributional_local_closure_active_mask.shape != (batch, 4)
                or distributional_local_closure_active_mask.dtype is not torch.bool
                or distributional_local_closure_active_mask.device != probabilities.device
            ):
                raise ValueError(
                    "distributional_local_closure_active_mask must be boolean with shape [B,4]"
                )
            row_sums = target_distributional_local_clustering.sum(dim=-1)
            active_sums = row_sums[distributional_local_closure_active_mask]
            if active_sums.numel() and not torch.allclose(
                active_sums, torch.ones_like(active_sums), atol=1e-5, rtol=0.0
            ):
                raise ValueError("active distributional local-closure rows must sum to one")
        if (
            self.config.mode == "degree_clustering_distributional_dclr_feasible"
            and target_distributional_local_clustering is None
        ):
            raise ValueError(
                "degree_clustering_distributional_dclr_feasible requires distributional local-closure targets"
            )

        adjacency = torch.zeros((batch, nodes, nodes), dtype=torch.bool, device=probabilities.device)
        integer_degrees = torch.zeros((batch, nodes), dtype=torch.long, device=probabilities.device)
        errors = torch.zeros(batch, dtype=probabilities.dtype, device=probabilities.device)
        repair_steps = torch.zeros(batch, dtype=torch.long, device=probabilities.device)
        realized_transitivity = torch.zeros(batch, dtype=probabilities.dtype, device=probabilities.device)
        target_transitivity_out = torch.full(
            (batch,), float("nan"), dtype=probabilities.dtype, device=probabilities.device
        )
        target_triangle_count = torch.full_like(target_transitivity_out, float("nan"))
        realized_triangle_count = torch.zeros(batch, dtype=torch.long, device=probabilities.device)
        transitivity_abs_error = torch.full_like(target_transitivity_out, float("nan"))
        triangle_swap_steps = torch.zeros(batch, dtype=torch.long, device=probabilities.device)
        local_closure_error_before = torch.full_like(target_transitivity_out, float("nan"))
        local_closure_error_after = torch.full_like(target_transitivity_out, float("nan"))
        local_closure_swap_steps = torch.zeros(batch, dtype=torch.long, device=probabilities.device)
        triangle_count_drift = torch.zeros(batch, dtype=torch.long, device=probabilities.device)
        realized_local_clustering = torch.full(
            (batch, 4), float("nan"), dtype=probabilities.dtype, device=probabilities.device
        )
        distributional_local_closure_error_before = torch.full_like(
            target_transitivity_out, float("nan")
        )
        distributional_local_closure_error_after = torch.full_like(
            target_transitivity_out, float("nan")
        )
        realized_distributional_local_clustering = torch.full(
            (batch, 4, 8), float("nan"), dtype=probabilities.dtype, device=probabilities.device
        )

        if self.config.mode == "threshold":
            pair_mask = node_mask[:, :, None] & node_mask[:, None, :]
            diagonal = torch.eye(nodes, dtype=torch.bool, device=probabilities.device)[None]
            adjacency = (probabilities >= self.config.threshold) & pair_mask & ~diagonal
            integer_degrees = adjacency.to(torch.long).sum(dim=-1)
            differences = torch.abs(integer_degrees.to(target_degrees.dtype) - target_degrees)
            masked = differences.masked_fill(~node_mask, 0.0)
            errors = masked.max(dim=1).values
            return HardProjectionResult(
                adjacency=adjacency,
                integer_degrees=integer_degrees,
                max_integer_degree_error=errors,
                graphical_repair_steps=repair_steps,
                target_transitivity=target_transitivity_out,
                realized_transitivity=realized_transitivity,
                target_triangle_count=target_triangle_count,
                realized_triangle_count=realized_triangle_count,
                transitivity_abs_error=transitivity_abs_error,
                triangle_swap_steps=triangle_swap_steps,
                local_closure_error_before=local_closure_error_before,
                local_closure_error_after=local_closure_error_after,
                local_closure_swap_steps=local_closure_swap_steps,
                triangle_count_drift=triangle_count_drift,
                realized_local_clustering=realized_local_clustering,
                distributional_local_closure_error_before=distributional_local_closure_error_before,
                distributional_local_closure_error_after=distributional_local_closure_error_after,
                realized_distributional_local_clustering=realized_distributional_local_clustering,
                mode=self.config.mode,
            )

        for row in range(batch):
            count = int(node_mask[row].sum().item())
            probs = probabilities[row, :count, :count].detach().cpu()
            target = target_degrees[row, :count].detach().cpu()
            signatures = _node_signature(probs)
            rounded = _sum_preserving_integer_round(target, signatures)
            graphical, steps = _repair_to_graphical(
                rounded,
                target,
                signatures,
                limit=self.config.graphical_repair_limit,
            )
            target_t = (
                float(target_transitivity[row].detach().cpu().item())
                if target_transitivity is not None
                else None
            )
            realized, realized_t, triangles, target_triangles, triangle_steps = _affinity_havel_hakimi(
                probs,
                graphical,
                signatures,
                mode=self.config.mode,
                target_transitivity=target_t,
                triangle_swap_rounds=self.config.triangle_swap_rounds,
                triangle_candidate_edges=self.config.triangle_candidate_edges,
                swap_rounds=self.config.swap_rounds,
                swap_candidate_edges=self.config.swap_candidate_edges,
            )
            if self.config.mode == "degree_clustering_distributional_dclr_feasible":
                assert target_distributional_local_clustering is not None
                assert distributional_local_closure_active_mask is not None
                realized_np = realized.numpy().astype(np.bool_, copy=True)
                target_histogram = (
                    target_distributional_local_clustering[row]
                    .detach().cpu().to(torch.float64).numpy()
                )
                target_distributional_mask = (
                    distributional_local_closure_active_mask[row]
                    .detach().cpu().numpy().astype(np.bool_)
                )
                before_histogram, _ = _hard_distributional_local_closure_histogram(realized_np)
                before_distributional_error = _distributional_local_closure_error(
                    before_histogram, target_histogram, target_distributional_mask
                )
                before_profile, _ = _hard_local_closure_profile(realized_np)
                before_triangles = _triangle_count(realized_np)
                if apply_local_closure_redistribution:
                    realized_np, local_steps, after_distributional_error = (
                        _degree_preserving_distributional_local_closure_redistribution(
                            realized_np,
                            probs.to(torch.float64).numpy(),
                            target_histogram=target_histogram,
                            active_mask=target_distributional_mask,
                            rounds=self.config.local_closure_swap_rounds,
                            candidate_edges=self.config.local_closure_candidate_edges,
                        )
                    )
                else:
                    local_steps = 0
                    after_distributional_error = before_distributional_error
                after_triangles = _triangle_count(realized_np)
                after_histogram, _ = _hard_distributional_local_closure_histogram(realized_np)
                after_profile, _ = _hard_local_closure_profile(realized_np)
                realized = torch.from_numpy(realized_np)
                triangles = after_triangles
                realized_t = _transitivity_from_triangle_count(
                    np.asarray(graphical, dtype=np.int64), after_triangles
                )
                distributional_local_closure_error_before[row] = before_distributional_error
                distributional_local_closure_error_after[row] = after_distributional_error
                local_closure_swap_steps[row] = local_steps
                triangle_count_drift[row] = after_triangles - before_triangles
                realized_local_clustering[row] = torch.as_tensor(
                    after_profile, dtype=probabilities.dtype, device=probabilities.device
                )
                realized_distributional_local_clustering[row] = torch.as_tensor(
                    after_histogram, dtype=probabilities.dtype, device=probabilities.device
                )
                if target_local_clustering is not None and local_closure_active_mask is not None:
                    target_profile = target_local_clustering[row].detach().cpu().to(torch.float64).numpy()
                    target_mask = local_closure_active_mask[row].detach().cpu().numpy().astype(np.bool_)
                    before_error = _local_closure_error(
                        before_profile, target_profile, target_mask
                    )
                    after_error = _local_closure_error(
                        after_profile, target_profile, target_mask
                    )
                    local_closure_error_before[row] = before_error
                    local_closure_error_after[row] = after_error

            if self.config.mode == "degree_clustering_dclr_feasible":
                assert target_local_clustering is not None
                assert local_closure_active_mask is not None
                realized_np = realized.numpy().astype(np.bool_, copy=True)
                target_profile = target_local_clustering[row].detach().cpu().to(torch.float64).numpy()
                target_mask = local_closure_active_mask[row].detach().cpu().numpy().astype(np.bool_)
                before_profile, _ = _hard_local_closure_profile(realized_np)
                before_error = _local_closure_error(before_profile, target_profile, target_mask)
                before_triangles = _triangle_count(realized_np)
                if apply_local_closure_redistribution:
                    realized_np, local_steps, after_error = _degree_preserving_local_closure_redistribution(
                        realized_np,
                        probs.to(torch.float64).numpy(),
                        target_local_clustering=target_profile,
                        active_mask=target_mask,
                        rounds=self.config.local_closure_swap_rounds,
                        candidate_edges=self.config.local_closure_candidate_edges,
                    )
                else:
                    # v2.4.1 training path: preserve the Stage-A hard graph for
                    # straight-through topology losses.  DCLR remains trained
                    # differentiably through the soft local-closure objectives
                    # and is applied in full during generation/evaluation.
                    local_steps = 0
                    after_error = before_error
                after_triangles = _triangle_count(realized_np)
                after_profile, _ = _hard_local_closure_profile(realized_np)
                realized = torch.from_numpy(realized_np)
                triangles = after_triangles
                realized_t = _transitivity_from_triangle_count(
                    np.asarray(graphical, dtype=np.int64), after_triangles
                )
                local_closure_error_before[row] = before_error
                local_closure_error_after[row] = after_error
                local_closure_swap_steps[row] = local_steps
                triangle_count_drift[row] = after_triangles - before_triangles
                realized_local_clustering[row] = torch.as_tensor(
                    after_profile, dtype=probabilities.dtype, device=probabilities.device
                )
            adjacency[row, :count, :count] = realized.to(probabilities.device)
            integer_degrees[row, :count] = torch.tensor(
                graphical, dtype=torch.long, device=probabilities.device
            )
            errors[row] = torch.max(
                torch.abs(
                    integer_degrees[row, :count].to(target_degrees.dtype)
                    - target_degrees[row, :count]
                )
            )
            repair_steps[row] = steps
            realized_transitivity[row] = realized_t
            realized_triangle_count[row] = triangles
            triangle_swap_steps[row] = triangle_steps
            if target_t is not None:
                target_transitivity_out[row] = target_t
                target_triangle_count[row] = target_triangles
                transitivity_abs_error[row] = abs(realized_t - target_t)

        return HardProjectionResult(
            adjacency=adjacency,
            integer_degrees=integer_degrees,
            max_integer_degree_error=errors,
            graphical_repair_steps=repair_steps,
            target_transitivity=target_transitivity_out,
            realized_transitivity=realized_transitivity,
            target_triangle_count=target_triangle_count,
            realized_triangle_count=realized_triangle_count,
            transitivity_abs_error=transitivity_abs_error,
            triangle_swap_steps=triangle_swap_steps,
            local_closure_error_before=local_closure_error_before,
            local_closure_error_after=local_closure_error_after,
            local_closure_swap_steps=local_closure_swap_steps,
            triangle_count_drift=triangle_count_drift,
            realized_local_clustering=realized_local_clustering,
            distributional_local_closure_error_before=distributional_local_closure_error_before,
            distributional_local_closure_error_after=distributional_local_closure_error_after,
            realized_distributional_local_clustering=realized_distributional_local_clustering,
            mode=self.config.mode,
        )



__all__ = [
    "FeasibleHardProjection",
    "HardProjectionConfig",
    "HardProjectionResult",
]
