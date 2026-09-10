"""Closed audit for the preregistered SCOPE target-only mechanism gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterable, Sequence

import networkx as nx
import numpy as np
import torch
from torch import Tensor

from topogenfound.evaluation.graph_statistics import (
    clustering_histogram,
    degree_histogram,
    spectral_histogram,
)
from topogenfound.evaluation.mmd import gaussian_emd_mmd

from .protocol import SCOPEJobSpec
from .runner import _load_sealed_records


_TARGETS = ("AIDS", "MSRC_21C", "PTC_FR")
_RATIOS = (0.10, 0.25)
_SEEDS = (42, 43, 44)
_METHODS = ("legacy_target_only", "scope_target_only")
_PRIMARY_METRICS = ("degree_mmd", "clustering_mmd", "spectral_mmd")


@dataclass(frozen=True)
class ScopeAuditResult:
    decision: str
    protocol: dict[str, object]
    science: dict[str, object]
    target_metrics: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _expected_keys() -> set[tuple[str, float, int, str]]:
    return {
        (target, ratio, seed, method)
        for target in _TARGETS
        for ratio in _RATIOS
        for seed in _SEEDS
        for method in _METHODS
    }


def _row_key(row: dict[str, object]) -> tuple[str, float, int, str]:
    return (
        str(row["target"]),
        float(row["ratio"]),
        int(row["seed"]),
        str(row["method"]),
    )


def _relative_not_worse(scope: float, legacy: float, fraction: float) -> bool:
    if legacy == 0.0:
        return scope == 0.0
    return scope <= legacy * (1.0 + fraction)


def _relative_improved(scope: float, legacy: float, fraction: float) -> bool:
    if legacy == 0.0:
        return False
    return scope <= legacy * (1.0 - fraction)


def audit_cell_rows(
    rows: Sequence[dict[str, object]],
    *,
    reproducibility_passed: bool,
) -> ScopeAuditResult:
    """Evaluate only the frozen preregistered gates; never tune thresholds here."""

    keys = [_row_key(row) for row in rows]
    expected = _expected_keys()
    matrix_complete = len(keys) == 36 and len(set(keys)) == 36 and set(keys) == expected
    boundary_passed = all(
        int(row.get(name, 0)) == 0
        for row in rows
        for name in (
            "validation_access_count",
            "test_access_count",
            "source_access_count",
            "forbidden_postprocess_count",
        )
    )
    scope_rows = [row for row in rows if row.get("method") == "scope_target_only"]
    scope_modes = {str(row.get("hard_realization_mode", "")) for row in scope_rows}
    allowed_modes = {
        "degree_clustering_feasible",
        "degree_clustering_dclr_feasible",
        "degree_clustering_distributional_dclr_feasible",
    }
    hard_mode_consistent = (
        len(scope_rows) == 18
        and len(scope_modes) == 1
        and next(iter(scope_modes), "") in allowed_modes
    )
    protocol = {
        "matrix_complete": matrix_complete,
        "boundary_passed": boundary_passed,
        "reproducibility_passed": bool(reproducibility_passed),
        "hard_mode_consistent": hard_mode_consistent,
    }
    protocol["all_passed"] = all(protocol.values())

    no_collapse = len(scope_rows) == 18 and all(
        float(row.get("empty_ratio", 1.0)) <= 0.10
        and float(row.get("complete_ratio", 1.0)) <= 0.10
        for row in scope_rows
    )
    density_responsive = sum(
        float(row.get("density_edge_increase_mean", -1.0)) > 0.0
        and float(row.get("density_flip_ratio", 0.0)) >= 0.05
        for row in scope_rows
    )
    degree_responsive = sum(
        float(row.get("degree_response", 0.0)) > 0.0
        and float(row.get("degree_density_drift", 1.0)) <= 0.05
        and float(row.get("degree_flip_ratio", 0.0)) >= 0.02
        for row in scope_rows
    )
    residual_responsive = sum(
        float(row.get("residual_nondensity_response", 0.0)) > 0.0
        and float(row.get("residual_density_drift", 1.0)) <= 0.05
        and float(row.get("residual_flip_ratio", 0.0)) >= 0.01
        for row in scope_rows
    )
    projection_passed = len(scope_rows) == 18 and all(
        bool(row.get("projection_converged", False))
        and float(row.get("max_degree_error", float("inf"))) <= 1e-3
        for row in scope_rows
    )
    selected_hard_mode = next(iter(scope_modes), "") if hard_mode_consistent else ""
    hard_realization_passed = len(scope_rows) == 18 and hard_mode_consistent and all(
        row.get("hard_realization_mode") == selected_hard_mode
        and float(row.get("max_hard_integer_degree_error", float("inf"))) <= 1.0
        for row in scope_rows
    )
    dclr_hard_invariants_passed = True
    local_closure_responsive = 0
    if selected_hard_mode in {
        "degree_clustering_dclr_feasible",
        "degree_clustering_distributional_dclr_feasible",
    }:
        if selected_hard_mode == "degree_clustering_distributional_dclr_feasible":
            before_key = "mean_distributional_local_closure_error_before"
            after_key = "mean_distributional_local_closure_error_after"
        else:
            before_key = "mean_local_closure_error_before"
            after_key = "mean_local_closure_error_after"
        dclr_hard_invariants_passed = len(scope_rows) == 18 and all(
            int(row.get("max_abs_triangle_count_drift", 1)) == 0
            and float(row.get(after_key, float("inf")))
            <= float(row.get(before_key, float("-inf"))) + 1e-12
            for row in scope_rows
        )
        local_closure_responsive = sum(
            int(row.get("local_closure_intervention_eligible_graphs", 0)) > 0
            and float(row.get("local_closure_directional_response", 0.0)) > 0.0
            and float(row.get("local_closure_density_drift", 1.0)) <= 0.05
            and float(row.get("local_closure_transitivity_drift", 1.0)) <= 1e-9
            and float(row.get("local_closure_flip_ratio", 0.0)) > 0.0
            for row in scope_rows
        )

    target_metrics: dict[str, object] = {}
    noninferiority = True
    improved_targets = 0
    if matrix_complete:
        for target in _TARGETS:
            summary: dict[str, object] = {}
            improved_metric_count = 0
            for metric in _PRIMARY_METRICS:
                legacy_values = [
                    float(row[metric])
                    for row in rows
                    if row["target"] == target and row["method"] == "legacy_target_only"
                ]
                scope_values = [
                    float(row[metric])
                    for row in rows
                    if row["target"] == target and row["method"] == "scope_target_only"
                ]
                legacy_mean = float(np.mean(legacy_values))
                scope_mean = float(np.mean(scope_values))
                not_worse = _relative_not_worse(scope_mean, legacy_mean, 0.05)
                improved = _relative_improved(scope_mean, legacy_mean, 0.05)
                noninferiority &= not_worse
                improved_metric_count += int(improved)
                summary[metric] = {
                    "legacy_mean": legacy_mean,
                    "scope_mean": scope_mean,
                    "not_worse_5pct": not_worse,
                    "improved_5pct": improved,
                }
            summary["improved_metric_count"] = improved_metric_count
            improved_targets += int(improved_metric_count >= 2)
            target_metrics[target] = summary
    else:
        noninferiority = False

    topology_improvement = improved_targets >= 2
    science = {
        "no_collapse": no_collapse,
        "density_responsive_cells": density_responsive,
        "degree_responsive_cells": degree_responsive,
        "residual_responsive_cells": residual_responsive,
        "projection_passed": projection_passed,
        "hard_realization_passed": hard_realization_passed,
        "dclr_hard_invariants_passed": dclr_hard_invariants_passed,
        "local_closure_responsive_cells": local_closure_responsive,
        "local_closure_gate_frozen": False,
        "topology_noninferiority": noninferiority,
        "targets_with_two_improved_metrics": improved_targets,
        "topology_improvement": topology_improvement,
    }
    science["all_passed"] = (
        no_collapse
        and density_responsive == 18
        and degree_responsive >= 15
        and residual_responsive >= 12
        and projection_passed
        and hard_realization_passed
        and dclr_hard_invariants_passed
        and noninferiority
        and topology_improvement
    )

    if not protocol["all_passed"]:
        decision = "SCOPE_PROTOCOL_FAILURE"
    elif science["all_passed"]:
        decision = "SCOPE_TARGET_ONLY_PASS"
    else:
        decision = "SCOPE_SCIENTIFIC_FAILURE"
    return ScopeAuditResult(decision, protocol, science, target_metrics)


def _nx_graphs(adjacency: Tensor, node_mask: Tensor) -> list[nx.Graph]:
    graphs: list[nx.Graph] = []
    for index in range(adjacency.shape[0]):
        count = int(node_mask[index].sum().item())
        matrix = adjacency[index, :count, :count].detach().cpu().to(torch.bool).numpy()
        graphs.append(nx.from_numpy_array(matrix))
    return graphs


def _reference_graphs(records: Sequence[object]) -> list[nx.Graph]:
    return [
        nx.from_numpy_array(record.adjacency.detach().cpu().to(torch.bool).numpy())
        for record in records
    ]


def _mmd_metrics(reference: Sequence[nx.Graph], generated: Sequence[nx.Graph], width: int) -> dict[str, float]:
    degree_ref = [degree_histogram(graph, width) for graph in reference]
    degree_gen = [degree_histogram(graph, width) for graph in generated]
    clustering_ref = [clustering_histogram(graph, 100) for graph in reference]
    clustering_gen = [clustering_histogram(graph, 100) for graph in generated]
    spectral_ref = [spectral_histogram(graph, 200) for graph in reference]
    spectral_gen = [spectral_histogram(graph, 200) for graph in generated]
    return {
        "degree_mmd": gaussian_emd_mmd(
            degree_ref, degree_gen, width=width, sigma=1.0, distance_scaling=float(width)
        ),
        "clustering_mmd": gaussian_emd_mmd(
            clustering_ref, clustering_gen, width=100, sigma=0.1, distance_scaling=100.0
        ),
        "spectral_mmd": gaussian_emd_mmd(
            spectral_ref, spectral_gen, width=200, sigma=1.0, distance_scaling=200.0
        ),
    }


def _edge_counts(adjacency: Tensor, node_mask: Tensor) -> Tensor:
    weights = node_mask.to(torch.float64)
    degrees = adjacency.to(torch.float64).sum(dim=-1)
    return (degrees * weights).sum(dim=1) / 2.0


def _densities(adjacency: Tensor, node_mask: Tensor) -> Tensor:
    counts = node_mask.sum(dim=1).to(torch.float64)
    return _edge_counts(adjacency, node_mask) / (counts * (counts - 1.0) / 2.0)


def _flip_ratio(left: Tensor, right: Tensor, node_mask: Tensor) -> float:
    nodes = left.shape[1]
    upper = torch.triu(torch.ones(nodes, nodes, dtype=torch.bool), diagonal=1)[None]
    active = node_mask[:, :, None] & node_mask[:, None, :] & upper
    flips = (left.to(torch.bool) ^ right.to(torch.bool)) & active
    ratios = flips.sum(dim=(1, 2)).to(torch.float64) / active.sum(dim=(1, 2)).clamp_min(1).to(torch.float64)
    return float(ratios.mean())


def _degree_response(left: Tensor, right: Tensor, node_mask: Tensor) -> float:
    responses = []
    for index in range(left.shape[0]):
        count = int(node_mask[index].sum().item())
        ldeg = left[index, :count, :count].to(torch.float64).sum(dim=-1).sort().values
        rdeg = right[index, :count, :count].to(torch.float64).sum(dim=-1).sort().values
        responses.append(torch.mean(torch.abs(ldeg - rdeg)) / max(1, count - 1))
    return float(torch.stack(responses).mean())


def _nondensity_response(left: Tensor, right: Tensor, node_mask: Tensor) -> float:
    degree = _degree_response(left, right, node_mask)
    left_graphs = _nx_graphs(left, node_mask)
    right_graphs = _nx_graphs(right, node_mask)
    responses = []
    for lg, rg in zip(left_graphs, right_graphs, strict=True):
        lc = clustering_histogram(lg, 100); rc = clustering_histogram(rg, 100)
        ls = spectral_histogram(lg, 200); rs = spectral_histogram(rg, 200)
        lc = lc / max(lc.sum(), 1.0); rc = rc / max(rc.sum(), 1.0)
        ls = ls / max(ls.sum(), 1.0); rs = rs / max(rs.sum(), 1.0)
        responses.append(0.5 * np.abs(lc - rc).sum() + 0.5 * np.abs(ls - rs).sum())
    return degree + float(np.mean(responses))


def _distributional_directional_response(
    base_target: Tensor,
    intervention_target: Tensor,
    base_realized: Tensor,
    intervention_realized: Tensor,
    active_mask: Tensor,
) -> float:
    """Measure whether realized conditional CDF motion follows the target motion."""

    tensors = (base_target, intervention_target, base_realized, intervention_realized)
    if any(value.ndim != 3 for value in tensors):
        raise ValueError("distributional closure tensors must have shape [B,K,H]")
    if not all(value.shape == base_target.shape for value in tensors[1:]):
        raise ValueError("distributional closure tensors must share a shape")
    if active_mask.shape != base_target.shape[:2]:
        raise ValueError("active_mask must have shape [B,K]")
    if base_target.shape[-1] < 2:
        return 0.0

    target_delta = (
        torch.cumsum(intervention_target.to(torch.float64), dim=-1)[..., :-1]
        - torch.cumsum(base_target.to(torch.float64), dim=-1)[..., :-1]
    )
    realized_delta = (
        torch.cumsum(intervention_realized.to(torch.float64), dim=-1)[..., :-1]
        - torch.cumsum(base_realized.to(torch.float64), dim=-1)[..., :-1]
    )
    informative = active_mask.to(torch.bool) & (target_delta.abs().sum(dim=-1) > 1e-12)
    if not bool(informative.any()):
        return 0.0
    target = target_delta[informative]
    realized = realized_delta[informative]
    denominator = target.square().sum(dim=-1).clamp_min(1e-12)
    aligned = (target * realized).sum(dim=-1) / denominator
    return float(aligned.mean())


def _job_from_provenance(provenance: dict[str, object], run: Path, data_root: Path) -> SCOPEJobSpec:
    return SCOPEJobSpec(
        target=str(provenance["target"]), ratio=float(provenance["ratio"]), seed=int(provenance["seed"]),
        method=str(provenance["method"]), optimizer_steps=int(provenance["optimizer_steps"]),
        batch_size=int(provenance["batch_size"]), learning_rate=float(provenance["learning_rate"]),
        generated_graphs=int(provenance["generated_graphs"]), threshold=float(provenance["threshold"]),
        evaluation_degree_width=int(provenance["evaluation_degree_width"]),
        projection_iterations=int(provenance["projection_iterations"]),
        projection_max_iterations=int(provenance["projection_max_iterations"]),
        projection_check_interval=int(provenance["projection_check_interval"]),
        projection_damping=float(provenance["projection_damping"]),
        projection_max_dual_step=float(provenance["projection_max_dual_step"]),
        projection_continuation_min_step=float(provenance["projection_continuation_min_step"]),
        projection_continuation_max_attempts=int(provenance["projection_continuation_max_attempts"]),
        projection_continuation_max_rejections_without_progress=(
            None
            if provenance.get("projection_continuation_max_rejections_without_progress") is None
            else int(provenance["projection_continuation_max_rejections_without_progress"])
        ),
        projection_continuation_min_iterations=int(provenance["projection_continuation_min_iterations"]),
        projection_tolerance=float(provenance["projection_tolerance"]),
        hard_realization_mode=str(provenance["hard_realization_mode"]),
        hard_triangle_swap_rounds=int(provenance["hard_triangle_swap_rounds"]),
        hard_triangle_candidate_edges=int(provenance["hard_triangle_candidate_edges"]),
        hard_affinity_swap_rounds=int(provenance["hard_affinity_swap_rounds"]),
        hard_affinity_candidate_edges=int(provenance["hard_affinity_candidate_edges"]),
        hard_local_closure_swap_rounds=int(provenance.get("hard_local_closure_swap_rounds", 0)),
        hard_local_closure_candidate_edges=int(provenance.get("hard_local_closure_candidate_edges", 64)),
        local_closure_loss_weight=float(provenance.get("local_closure_loss_weight", 0.0)),
        local_closure_intervention_weight=float(provenance.get("local_closure_intervention_weight", 0.0)),
        training_local_closure_redistribution=str(
            provenance.get("training_local_closure_redistribution", "enabled")
        ),
        distributional_intervention_gradient_mode=str(
            provenance.get("distributional_intervention_gradient_mode", "relative")
        ),
        projection_input_gauge=str(
            provenance.get("projection_input_gauge", "none")
        ),
        projection_input_max_abs=(
            None
            if provenance.get("projection_input_max_abs") is None
            else float(provenance["projection_input_max_abs"])
        ),
        projection_input_conditioning=str(
            provenance.get(
                "projection_input_conditioning",
                "uniform_graph_scale",
            )
        ),
        data_root=Path(data_root),
        output_directory=run, paired_cell_identity=str(provenance["paired_cell_identity"]),
        protocol_hash=str(provenance["protocol_hash"]), config_hash=str(provenance["config_hash"]),
    )


def collect_cell_row(run: Path, *, data_root: Path) -> dict[str, object]:
    run = Path(run)
    provenance = json.loads((run / "provenance.json").read_text())
    tensors = torch.load(run / "generated_graphs.pt", map_location="cpu", weights_only=True)
    job = _job_from_provenance(provenance, run, Path(data_root))
    records = _load_sealed_records(job)
    reference = _reference_graphs(records)
    generated = _nx_graphs(tensors["adjacency"], tensors["node_mask"])
    metrics = _mmd_metrics(reference, generated, job.evaluation_degree_width)
    edges = _edge_counts(tensors["adjacency"], tensors["node_mask"])
    counts = tensors["node_mask"].sum(dim=1).to(torch.float64)
    maximum_edges = counts * (counts - 1.0) / 2.0
    row: dict[str, object] = {
        "target": job.target, "ratio": job.ratio, "seed": job.seed, "method": job.method,
        **metrics,
        "empty_ratio": float((edges == 0).to(torch.float64).mean()),
        "complete_ratio": float((edges == maximum_edges).to(torch.float64).mean()),
        "validation_access_count": int(provenance["validation_access_count"]),
        "test_access_count": int(provenance["test_access_count"]),
        "source_access_count": int(provenance["source_access_count"]),
        "forbidden_postprocess_count": int(provenance["forbidden_postprocess_count"]),
    }
    if job.method == "scope_target_only":
        interventions = tensors["interventions"]
        base = tensors["adjacency"]
        mask = tensors["node_mask"]
        density = interventions["density"]["adjacency"]
        degree = interventions["degree"]["adjacency"]
        residual = interventions["residual_pair"]["adjacency"]
        projection = json.loads((run / "projection_evidence.json").read_text())
        row.update({
            "density_edge_increase_mean": float((_edge_counts(density, mask) - _edge_counts(base, mask)).mean()),
            "density_flip_ratio": _flip_ratio(base, density, mask),
            "degree_response": _degree_response(base, degree, mask),
            "degree_density_drift": float(torch.abs(_densities(degree, mask) - _densities(base, mask)).mean()),
            "degree_flip_ratio": _flip_ratio(base, degree, mask),
            "residual_nondensity_response": _nondensity_response(base, residual, mask),
            "residual_density_drift": float(torch.abs(_densities(residual, mask) - _densities(base, mask)).mean()),
            "residual_flip_ratio": _flip_ratio(base, residual, mask),
            "projection_converged": bool(projection["all_converged"]),
            "max_degree_error": float(projection["max_degree_error"]),
            "hard_realization_mode": str(projection.get("hard_realization_mode", "")),
            "max_hard_integer_degree_error": float(
                projection.get("max_hard_integer_degree_error", float("inf"))
            ),
            "mean_hard_transitivity_abs_error": float(
                projection.get("mean_hard_transitivity_abs_error", float("inf"))
            ),
            "max_hard_transitivity_abs_error": float(
                projection.get("max_hard_transitivity_abs_error", float("inf"))
            ),
            "max_triangle_swap_steps": int(
                projection.get("max_triangle_swap_steps", 0)
            ),
            "max_abs_triangle_count_drift": int(
                projection.get("max_abs_triangle_count_drift", 0)
            ),
            "mean_local_closure_error_before": float(
                projection.get("mean_local_closure_error_before", 0.0)
            ),
            "mean_local_closure_error_after": float(
                projection.get("mean_local_closure_error_after", 0.0)
            ),
            "max_local_closure_error_after": float(
                projection.get("max_local_closure_error_after", 0.0)
            ),
            "mean_local_closure_improvement": float(
                projection.get("mean_local_closure_improvement", 0.0)
            ),
            "mean_distributional_local_closure_error_before": float(
                projection.get("mean_distributional_local_closure_error_before", 0.0)
            ),
            "mean_distributional_local_closure_error_after": float(
                projection.get("mean_distributional_local_closure_error_after", 0.0)
            ),
            "max_distributional_local_closure_error_after": float(
                projection.get("max_distributional_local_closure_error_after", 0.0)
            ),
            "mean_distributional_local_closure_improvement": float(
                projection.get("mean_distributional_local_closure_improvement", 0.0)
            ),
            "max_local_closure_swap_steps": int(
                projection.get("max_local_closure_swap_steps", 0)
            ),
            "local_closure_intervention_eligible_graphs": int(
                projection.get("local_closure_intervention_eligible_graphs", 0)
            ),
            "expected_hard_gap": projection.get("expected_hard_gap", {}),
        })
        local = interventions.get("local_closure")
        if local is not None:
            base_distributional_target = tensors.get("target_distributional_local_clustering")
            local_distributional_target = local.get("target_distributional_local_clustering")
            base_distributional_profile = tensors.get("realized_distributional_local_clustering")
            local_distributional_profile = local.get("realized_distributional_local_clustering")
            distributional_active = tensors.get("distributional_local_closure_active_mask")
            if all(value is not None for value in (
                base_distributional_target, local_distributional_target,
                base_distributional_profile, local_distributional_profile, distributional_active,
            )):
                response = _distributional_directional_response(
                    base_distributional_target, local_distributional_target,
                    base_distributional_profile, local_distributional_profile,
                    distributional_active,
                )
            else:
                base_target = tensors.get("target_local_clustering")
                local_target = local.get("target_local_clustering")
                base_profile = tensors.get("realized_local_clustering")
                local_profile = local.get("realized_local_clustering")
                if all(value is not None for value in (base_target, local_target, base_profile, local_profile)):
                    target_delta = local_target.to(torch.float64) - base_target.to(torch.float64)
                    changed = target_delta.abs() > 1e-12
                    realized_delta = local_profile.to(torch.float64) - base_profile.to(torch.float64)
                    directional = torch.sign(target_delta) * realized_delta
                    response = float(directional[changed].mean()) if bool(changed.any()) else 0.0
                else:
                    response = 0.0
            local_adjacency = local["adjacency"]
            row.update({
                "local_closure_directional_response": response,
                "local_closure_density_drift": float(
                    torch.abs(_densities(local_adjacency, mask) - _densities(base, mask)).mean()
                ),
                "local_closure_transitivity_drift": float(
                    torch.abs(
                        local["realized_transitivity"].to(torch.float64)
                        - tensors["realized_transitivity"].to(torch.float64)
                    ).mean()
                ),
                "local_closure_flip_ratio": _flip_ratio(base, local_adjacency, mask),
            })
    return row


def discover_runs(root: Path) -> tuple[Path, ...]:
    root = Path(root)
    runs = tuple(sorted(path.parent for path in root.rglob("ACCEPTED.json")))
    if not runs:
        raise FileNotFoundError(f"no accepted SCOPE runs found under {root}")
    return runs


def collect_cell_rows(root: Path, *, data_root: Path) -> list[dict[str, object]]:
    return [collect_cell_row(run, data_root=data_root) for run in discover_runs(root)]


def _hash_tensor_tree(value: object, digest) -> None:
    if isinstance(value, Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(str(tensor.dtype).encode()); digest.update(str(tuple(tensor.shape)).encode()); digest.update(tensor.numpy().tobytes())
    elif isinstance(value, dict):
        for key in sorted(value):
            digest.update(str(key).encode()); _hash_tensor_tree(value[key], digest)
    elif isinstance(value, (list, tuple)):
        for item in value: _hash_tensor_tree(item, digest)
    else:
        digest.update(json.dumps(value, sort_keys=True, default=str).encode())


def _tensor_tree_digest(value: object) -> str:
    digest = sha256(); _hash_tensor_tree(value, digest); return digest.hexdigest()


def compare_reproducibility(primary_root: Path, rerun_root: Path) -> tuple[bool, dict[str, object]]:
    reruns = [run for run in discover_runs(rerun_root) if json.loads((run / "provenance.json").read_text())["method"] == "scope_target_only"]
    if len(reruns) != 1:
        return False, {"reason": f"expected exactly one SCOPE rerun, found {len(reruns)}"}
    rerun = reruns[0]
    rp = json.loads((rerun / "provenance.json").read_text())
    matches = []
    for run in discover_runs(primary_root):
        pp = json.loads((run / "provenance.json").read_text())
        if all(pp[name] == rp[name] for name in ("target", "ratio", "seed", "method")):
            matches.append(run)
    if len(matches) != 1:
        return False, {"reason": f"matching primary runs: {len(matches)}"}
    primary = matches[0]
    pgen = torch.load(primary / "generated_graphs.pt", map_location="cpu", weights_only=True)
    rgen = torch.load(rerun / "generated_graphs.pt", map_location="cpu", weights_only=True)
    pckpt = torch.load(primary / "checkpoint.pt", map_location="cpu", weights_only=True)
    rckpt = torch.load(rerun / "checkpoint.pt", map_location="cpu", weights_only=True)
    generated_equal = _tensor_tree_digest(pgen) == _tensor_tree_digest(rgen)
    model_equal = _tensor_tree_digest(pckpt["model_state"]) == _tensor_tree_digest(rckpt["model_state"])
    identity_keys = (
        "target", "ratio", "seed", "method", "optimizer_step", "training_config_hash",
        "training_evidence_hash", "inner_fold_hashes", "intervention_tensor_hashes",
        "shared_noise_hashes", "validation_access_count", "test_access_count",
        "source_access_count", "forbidden_postprocess_count",
    )
    provenance_equal = all(json.loads((primary / "provenance.json").read_text())[key] == rp[key] for key in identity_keys)
    details = {"generated_equal": generated_equal, "model_equal": model_equal, "provenance_identity_equal": provenance_equal, "primary": str(primary), "rerun": str(rerun)}
    return all((generated_equal, model_equal, provenance_equal)), details


__all__ = [
    "ScopeAuditResult", "audit_cell_rows", "collect_cell_row", "collect_cell_rows",
    "compare_reproducibility", "discover_runs",
]
