from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Sequence

import yaml


_KEYS_V233 = (
    "protocol_version", "targets", "fewshot_ratios", "seeds", "methods",
    "optimizer_steps", "batch_size", "learning_rate", "generated_graphs",
    "residual_dim", "max_nodes", "projection_iterations", "projection_max_iterations",
    "projection_check_interval", "projection_damping", "projection_max_dual_step",
    "projection_continuation_min_step", "projection_continuation_max_attempts",
    "projection_continuation_min_iterations", "projection_tolerance",
    "hard_realization_mode", "hard_triangle_swap_rounds",
    "hard_triangle_candidate_edges", "hard_affinity_swap_rounds",
    "hard_affinity_candidate_edges",
    "strict_threshold", "evaluation_degree_width",
    "validation_access", "test_access", "source_access",
)
_KEYS_V24 = _KEYS_V233 + (
    "hard_local_closure_swap_rounds",
    "hard_local_closure_candidate_edges",
    "local_closure_loss_weight",
    "local_closure_intervention_weight",
)
_KEYS_V241 = _KEYS_V24 + ("training_local_closure_redistribution",)
_KEYS_V242 = _KEYS_V241
_KEYS_V243 = _KEYS_V242
_KEYS_V244 = _KEYS_V243 + (
    "projection_continuation_max_rejections_without_progress",
    "external_heldout_target",
    "external_heldout_preregistration_sha256",
)
_KEYS_V2415 = _KEYS_V244 + (
    "distributional_intervention_gradient_mode",
    "projection_input_gauge",
    "projection_input_max_abs",
)
_KEYS_V2416 = _KEYS_V2415 + ("projection_input_conditioning",)

_V2416_ABLATION_VERSIONS = {
    "scope-target-only-mechanism-v2.4.16-ablation-no-clustering-aware-realization",
    "scope-target-only-mechanism-v2.4.16-ablation-global-transitivity",
    "scope-target-only-mechanism-v2.4.16-ablation-mean-dclr",
}


def _hash(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class SCOPEMechanismProtocol:
    protocol_version: str
    targets: tuple[str, ...]
    fewshot_ratios: tuple[float, ...]
    seeds: tuple[int, ...]
    methods: tuple[str, ...]
    optimizer_steps: int
    batch_size: int
    learning_rate: float
    generated_graphs: int
    residual_dim: int
    max_nodes: int
    projection_iterations: int
    projection_max_iterations: int
    projection_check_interval: int
    projection_damping: float
    projection_max_dual_step: float
    projection_continuation_min_step: float
    projection_continuation_max_attempts: int
    projection_continuation_min_iterations: int
    projection_tolerance: float
    hard_realization_mode: str
    hard_triangle_swap_rounds: int
    hard_triangle_candidate_edges: int
    hard_affinity_swap_rounds: int
    hard_affinity_candidate_edges: int
    strict_threshold: float
    evaluation_degree_width: int
    validation_access: str
    test_access: str
    source_access: str
    hard_local_closure_swap_rounds: int = 0
    hard_local_closure_candidate_edges: int = 64
    local_closure_loss_weight: float = 0.0
    local_closure_intervention_weight: float = 0.0
    training_local_closure_redistribution: str = "enabled"
    projection_continuation_max_rejections_without_progress: int | None = None
    external_heldout_target: str | None = None
    external_heldout_preregistration_sha256: str | None = None
    distributional_intervention_gradient_mode: str = "relative"
    projection_input_gauge: str = "none"
    projection_input_max_abs: float | None = None
    projection_input_conditioning: str = "uniform_graph_scale"

    @classmethod
    def from_yaml(cls, path: Path) -> "SCOPEMechanismProtocol":
        payload = yaml.safe_load(Path(path).read_text())
        if not isinstance(payload, dict):
            raise ValueError("protocol YAML must contain a mapping")
        version = payload.get("protocol_version")
        if version == "scope-target-only-mechanism-v2.4.16-elementwise-clipped-distributional-intervention" or version in _V2416_ABLATION_VERSIONS:
            expected_keys = _KEYS_V2416
        elif version == "scope-target-only-mechanism-v2.4.15-gradient-conditioned-distributional-intervention":
            expected_keys = _KEYS_V2415
        elif version in {
            "scope-target-only-mechanism-v2.4.11-ablation-global-transitivity",
            "scope-target-only-mechanism-v2.4.11-ablation-mean-dclr",
            "scope-target-only-mechanism-v2.4.11-ablation-mean-dclr-stage-a",
            "scope-target-only-mechanism-v2.4.14-unseen-frankenstein-dhfr-panel",
            "scope-target-only-mechanism-v2.4.11-degree-boundary-identifiability-noop",
            "scope-target-only-mechanism-v2.4.10-distributional-empty-stratum-noop",
            "scope-target-only-mechanism-v2.4.9-deterministic-boundary-budget",
            "scope-target-only-mechanism-v2.4.8-stall-boundary-hessian-rescue",
            "scope-target-only-mechanism-v2.4.7-terminal-continuation-hessian-rescue",
            "scope-target-only-mechanism-v2.4.6-observable-resumable-equivalent-execution",
            "scope-target-only-mechanism-v2.4.5-tolerance-002",
        }:
            expected_keys = _KEYS_V244
        elif version == "scope-target-only-mechanism-v2.4.4-scale-aware-predictor-corrector":
            expected_keys = _KEYS_V244
        elif version == "scope-target-only-mechanism-v2.4.3-full-hessian-solver-revision":
            expected_keys = _KEYS_V243
        elif version == "scope-target-only-mechanism-v2.4.2-distributional-dclr":
            expected_keys = _KEYS_V242
        elif version == "scope-target-only-mechanism-v2.4.1-dclr-train-stage-a":
            expected_keys = _KEYS_V241
        elif version == "scope-target-only-mechanism-v2.4-degree-conditioned-local-closure":
            expected_keys = _KEYS_V24
        else:
            expected_keys = _KEYS_V233
        if tuple(payload) != expected_keys:
            raise ValueError(f"protocol keys must exactly match {expected_keys}")
        for name in ("targets", "fewshot_ratios", "seeds", "methods"):
            payload[name] = tuple(payload[name])
        protocol = cls(**payload)
        protocol._validate_frozen()
        return protocol

    def _validate_frozen(self) -> None:
        v2416 = "scope-target-only-mechanism-v2.4.16-elementwise-clipped-distributional-intervention"
        v2416_ablation_mechanisms = {
            "scope-target-only-mechanism-v2.4.16-ablation-no-clustering-aware-realization": {
                "hard_realization_mode": "degree_feasible",
                "hard_local_closure_swap_rounds": 0,
                "local_closure_loss_weight": 0.0,
                "local_closure_intervention_weight": 0.0,
                "training_local_closure_redistribution": "disabled",
                "distributional_intervention_gradient_mode": "relative",
            },
            "scope-target-only-mechanism-v2.4.16-ablation-global-transitivity": {
                "hard_realization_mode": "degree_clustering_feasible",
                "hard_local_closure_swap_rounds": 0,
                "local_closure_loss_weight": 0.0,
                "local_closure_intervention_weight": 0.0,
                "training_local_closure_redistribution": "disabled",
                "distributional_intervention_gradient_mode": "relative",
            },
            "scope-target-only-mechanism-v2.4.16-ablation-mean-dclr": {
                "hard_realization_mode": "degree_clustering_dclr_feasible",
                "hard_local_closure_swap_rounds": 32,
                "local_closure_loss_weight": 0.10,
                "local_closure_intervention_weight": 0.10,
                "training_local_closure_redistribution": "disabled",
                "distributional_intervention_gradient_mode": "relative",
            },
        }
        if self.protocol_version in v2416_ablation_mechanisms:
            mechanism = v2416_ablation_mechanisms[self.protocol_version]
            for name, expected in mechanism.items():
                if getattr(self, name) != expected:
                    raise ValueError(
                        f"frozen v2.4.16 ablation field changed: {name}"
                    )
            canonical = replace(
                self,
                protocol_version=v2416,
                hard_realization_mode=(
                    "degree_clustering_distributional_dclr_feasible"
                ),
                hard_local_closure_swap_rounds=32,
                local_closure_loss_weight=0.10,
                local_closure_intervention_weight=0.10,
                training_local_closure_redistribution="disabled",
                distributional_intervention_gradient_mode=(
                    "absolute_alignment_surrogate"
                ),
            )
            canonical._validate_frozen()
            return
        if self.protocol_version == v2416:
            if self.targets != ("FRANKENSTEIN", "DHFR"):
                raise ValueError(
                    "v2.4.16 unseen protocol targets must be FRANKENSTEIN and DHFR"
                )
            if self.distributional_intervention_gradient_mode != "absolute_alignment_surrogate":
                raise ValueError(
                    "v2.4.16 distributional intervention gradient mode must be "
                    "absolute_alignment_surrogate"
                )
            if self.projection_input_gauge != "node_additive_zero_row":
                raise ValueError(
                    "v2.4.16 projection input gauge must be node_additive_zero_row"
                )
            if self.projection_input_max_abs != 16.0:
                raise ValueError(
                    "v2.4.16 projection input max abs must be 16.0"
                )
            if self.projection_input_conditioning != "elementwise_clamp":
                raise ValueError(
                    "v2.4.16 projection input conditioning must be elementwise_clamp"
                )
            canonical = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.15-gradient-conditioned-distributional-intervention",
                projection_input_conditioning="uniform_graph_scale",
            )
            canonical._validate_frozen()
            return

        v2415 = "scope-target-only-mechanism-v2.4.15-gradient-conditioned-distributional-intervention"
        if self.protocol_version == v2415:
            if self.targets != ("FRANKENSTEIN", "DHFR"):
                raise ValueError(
                    "v2.4.15 unseen protocol targets must be FRANKENSTEIN and DHFR"
                )
            if self.distributional_intervention_gradient_mode != "absolute_alignment_surrogate":
                raise ValueError(
                    "v2.4.15 distributional intervention gradient mode must be "
                    "absolute_alignment_surrogate"
                )
            if self.projection_input_gauge != "node_additive_zero_row":
                raise ValueError(
                    "v2.4.15 projection input gauge must be node_additive_zero_row"
                )
            if self.projection_input_max_abs != 16.0:
                raise ValueError(
                    "v2.4.15 projection input max abs must be 16.0"
                )
            canonical = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.14-unseen-frankenstein-dhfr-panel",
                distributional_intervention_gradient_mode="relative",
                projection_input_gauge="none",
                projection_input_max_abs=None,
            )
            canonical._validate_frozen()
            return

        if self.distributional_intervention_gradient_mode != "relative":
            raise ValueError(
                "frozen protocol field changed: distributional_intervention_gradient_mode"
            )
        if self.projection_input_gauge != "none":
            raise ValueError("frozen protocol field changed: projection_input_gauge")
        if self.projection_input_max_abs is not None:
            raise ValueError("frozen protocol field changed: projection_input_max_abs")
        if self.projection_input_conditioning != "uniform_graph_scale":
            raise ValueError(
                "frozen protocol field changed: projection_input_conditioning"
            )

        if self.protocol_version == "scope-target-only-mechanism-v2.4.11-ablation-global-transitivity":
            canonical = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.11-degree-boundary-identifiability-noop",
                hard_realization_mode="degree_clustering_distributional_dclr_feasible",
                hard_local_closure_swap_rounds=32,
                local_closure_loss_weight=0.10,
                local_closure_intervention_weight=0.10,
            )
            canonical._validate_frozen()
            return

        if self.protocol_version == "scope-target-only-mechanism-v2.4.11-ablation-mean-dclr-stage-a":
            canonical = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.11-degree-boundary-identifiability-noop",
                hard_realization_mode="degree_clustering_distributional_dclr_feasible",
            )
            canonical._validate_frozen()
            return

        if self.protocol_version == "scope-target-only-mechanism-v2.4.11-ablation-mean-dclr":
            canonical = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.11-degree-boundary-identifiability-noop",
                hard_realization_mode="degree_clustering_distributional_dclr_feasible",
                training_local_closure_redistribution="disabled",
            )
            canonical._validate_frozen()
            return

        if self.protocol_version == "scope-target-only-mechanism-v2.4.14-unseen-frankenstein-dhfr-panel":
            expected_targets = ("FRANKENSTEIN", "DHFR")
            if self.targets != expected_targets:
                raise ValueError(
                    "v2.4.14 unseen protocol targets must be "
                    "FRANKENSTEIN and DHFR"
                )
            canonical = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.11-degree-boundary-identifiability-noop",
                targets=("AIDS", "MSRC_21C", "PTC_FR"),
            )
            canonical._validate_frozen()
            return

        if self.protocol_version == "scope-target-only-mechanism-v2.4.11-degree-boundary-identifiability-noop":
            predecessor = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.10-distributional-empty-stratum-noop",
            )
            predecessor._validate_frozen()
            return
        if self.protocol_version == "scope-target-only-mechanism-v2.4.10-distributional-empty-stratum-noop":
            predecessor = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.9-deterministic-boundary-budget",
            )
            predecessor._validate_frozen()
            return
        if self.protocol_version == "scope-target-only-mechanism-v2.4.9-deterministic-boundary-budget":
            predecessor = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.8-stall-boundary-hessian-rescue",
            )
            predecessor._validate_frozen()
            return
        if self.protocol_version == "scope-target-only-mechanism-v2.4.8-stall-boundary-hessian-rescue":
            predecessor = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.7-terminal-continuation-hessian-rescue",
            )
            predecessor._validate_frozen()
            return
        if self.protocol_version == "scope-target-only-mechanism-v2.4.7-terminal-continuation-hessian-rescue":
            predecessor = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.6-observable-resumable-equivalent-execution",
            )
            predecessor._validate_frozen()
            return
        if self.protocol_version == "scope-target-only-mechanism-v2.4.6-observable-resumable-equivalent-execution":
            predecessor = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.5-tolerance-002",
            )
            predecessor._validate_frozen()
            return
        if self.protocol_version == "scope-target-only-mechanism-v2.4.5-tolerance-002":
            if self.projection_tolerance != 0.002:
                raise ValueError(
                    "frozen protocol field changed: projection_tolerance"
                )
            predecessor = replace(
                self,
                protocol_version="scope-target-only-mechanism-v2.4.4-scale-aware-predictor-corrector",
                projection_tolerance=0.001,
            )
            predecessor._validate_frozen()
            return
        common = {
            "targets": ("AIDS", "MSRC_21C", "PTC_FR"),
            "fewshot_ratios": (0.10, 0.25),
            "seeds": (42, 43, 44),
            "methods": ("legacy_target_only", "scope_target_only"),
            "optimizer_steps": 1500, "batch_size": 8, "learning_rate": 0.001,
            "generated_graphs": 64, "residual_dim": 8, "max_nodes": 186,
            "projection_iterations": 32, "projection_max_iterations": 256,
            "projection_check_interval": 8, "projection_damping": 0.5,
            "projection_max_dual_step": 5.0,
            "projection_continuation_min_step": 0.0009765625,
            "projection_continuation_max_attempts": 256,
            "projection_continuation_min_iterations": 8,
            "projection_tolerance": 0.001,
            "hard_triangle_swap_rounds": 32,
            "hard_triangle_candidate_edges": 64,
            "hard_affinity_swap_rounds": 4,
            "hard_affinity_candidate_edges": 32,
            "strict_threshold": 0.5,
            "evaluation_degree_width": 512,
            "validation_access": "forbidden",
            "test_access": "forbidden",
            "source_access": "forbidden",
        }
        if self.protocol_version == "scope-target-only-mechanism-v2.3.3-symmetry-preserving-projection":
            expected = {
                **common,
                "hard_realization_mode": "degree_clustering_feasible",
                "hard_local_closure_swap_rounds": 0,
                "hard_local_closure_candidate_edges": 64,
                "local_closure_loss_weight": 0.0,
                "local_closure_intervention_weight": 0.0,
            }
        elif self.protocol_version == "scope-target-only-mechanism-v2.4-degree-conditioned-local-closure":
            expected = {
                **common,
                "hard_realization_mode": "degree_clustering_dclr_feasible",
                "hard_local_closure_swap_rounds": 32,
                "hard_local_closure_candidate_edges": 64,
                "local_closure_loss_weight": 0.10,
                "local_closure_intervention_weight": 0.10,
                "training_local_closure_redistribution": "enabled",
            }
        elif self.protocol_version == "scope-target-only-mechanism-v2.4.1-dclr-train-stage-a":
            expected = {
                **common,
                "hard_realization_mode": "degree_clustering_dclr_feasible",
                "hard_local_closure_swap_rounds": 32,
                "hard_local_closure_candidate_edges": 64,
                "local_closure_loss_weight": 0.10,
                "local_closure_intervention_weight": 0.10,
                "training_local_closure_redistribution": "disabled",
            }
        elif self.protocol_version == "scope-target-only-mechanism-v2.4.4-scale-aware-predictor-corrector":
            expected = {
                **common,
                "hard_realization_mode": "degree_clustering_distributional_dclr_feasible",
                "hard_local_closure_swap_rounds": 32,
                "hard_local_closure_candidate_edges": 64,
                "local_closure_loss_weight": 0.10,
                "local_closure_intervention_weight": 0.10,
                "training_local_closure_redistribution": "disabled",
                "projection_continuation_max_rejections_without_progress": 256,
                "external_heldout_target": "FIRSTMM_DB",
                "external_heldout_preregistration_sha256": "1ba37a1c8e76e998820982f159e91e8b8ba46e09115d64ef2287fa4b6f4afd3a",
            }
        elif self.protocol_version in {
            "scope-target-only-mechanism-v2.4.2-distributional-dclr",
            "scope-target-only-mechanism-v2.4.3-full-hessian-solver-revision",
        }:
            expected = {
                **common,
                "hard_realization_mode": "degree_clustering_distributional_dclr_feasible",
                "hard_local_closure_swap_rounds": 32,
                "hard_local_closure_candidate_edges": 64,
                "local_closure_loss_weight": 0.10,
                "local_closure_intervention_weight": 0.10,
                "training_local_closure_redistribution": "disabled",
            }
        else:
            raise ValueError("unsupported SCOPE mechanism protocol version")
        for name, value in expected.items():
            if getattr(self, name) != value:
                if name.endswith("_access"):
                    raise ValueError(f"{name} must remain forbidden")
                raise ValueError(f"frozen protocol field changed: {name}")


def scope_protocol_hash(protocol: SCOPEMechanismProtocol) -> str:
    if protocol.protocol_version == "scope-target-only-mechanism-v2.4.16-elementwise-clipped-distributional-intervention" or protocol.protocol_version in _V2416_ABLATION_VERSIONS:
        protocol._validate_frozen()
        payload = asdict(protocol)
        return _hash({name: payload[name] for name in _KEYS_V2416})
    if protocol.protocol_version == "scope-target-only-mechanism-v2.4.15-gradient-conditioned-distributional-intervention":
        protocol._validate_frozen()
        payload = asdict(protocol)
        return _hash({name: payload[name] for name in _KEYS_V2415})
    if protocol.protocol_version in {
        "scope-target-only-mechanism-v2.4.11-ablation-global-transitivity",
        "scope-target-only-mechanism-v2.4.11-ablation-mean-dclr",
        "scope-target-only-mechanism-v2.4.11-ablation-mean-dclr-stage-a",
        "scope-target-only-mechanism-v2.4.14-unseen-frankenstein-dhfr-panel",
        "scope-target-only-mechanism-v2.4.11-degree-boundary-identifiability-noop",
        "scope-target-only-mechanism-v2.4.10-distributional-empty-stratum-noop",
        "scope-target-only-mechanism-v2.4.9-deterministic-boundary-budget",
        "scope-target-only-mechanism-v2.4.8-stall-boundary-hessian-rescue",
        "scope-target-only-mechanism-v2.4.7-terminal-continuation-hessian-rescue",
        "scope-target-only-mechanism-v2.4.6-observable-resumable-equivalent-execution",
        "scope-target-only-mechanism-v2.4.5-tolerance-002",
    }:
        protocol._validate_frozen()
        payload = asdict(protocol)
        return _hash({name: payload[name] for name in _KEYS_V244})
    payload = asdict(protocol)

    key_sets = {
        "scope-target-only-mechanism-v2.3.3-symmetry-preserving-projection": _KEYS_V233,
        "scope-target-only-mechanism-v2.4-degree-conditioned-local-closure": _KEYS_V24,
        "scope-target-only-mechanism-v2.4.1-dclr-train-stage-a": _KEYS_V241,
        "scope-target-only-mechanism-v2.4.2-distributional-dclr": _KEYS_V242,
        "scope-target-only-mechanism-v2.4.3-full-hessian-solver-revision": _KEYS_V243,
        "scope-target-only-mechanism-v2.4.4-scale-aware-predictor-corrector": _KEYS_V244,
    }

    keys = key_sets.get(protocol.protocol_version)
    if keys is None:
        raise ValueError(
            "unsupported SCOPE mechanism protocol version"
        )

    return _hash({
        name: payload[name]
        for name in keys
    })


@dataclass(frozen=True)
class SCOPEJobSpec:
    target: str
    ratio: float
    seed: int
    method: str
    optimizer_steps: int
    batch_size: int
    learning_rate: float
    generated_graphs: int
    threshold: float
    evaluation_degree_width: int
    projection_iterations: int
    projection_max_iterations: int
    projection_check_interval: int
    projection_damping: float
    projection_max_dual_step: float
    projection_continuation_min_step: float
    projection_continuation_max_attempts: int
    projection_continuation_min_iterations: int
    projection_tolerance: float
    hard_realization_mode: str
    hard_triangle_swap_rounds: int
    hard_triangle_candidate_edges: int
    hard_affinity_swap_rounds: int
    hard_affinity_candidate_edges: int
    data_root: Path
    output_directory: Path
    paired_cell_identity: str
    protocol_hash: str
    config_hash: str
    hard_local_closure_swap_rounds: int = 0
    hard_local_closure_candidate_edges: int = 64
    local_closure_loss_weight: float = 0.0
    local_closure_intervention_weight: float = 0.0
    training_local_closure_redistribution: str = "enabled"
    projection_continuation_max_rejections_without_progress: int | None = None
    distributional_intervention_gradient_mode: str = "relative"
    projection_input_gauge: str = "none"
    projection_input_max_abs: float | None = None
    projection_input_conditioning: str = "uniform_graph_scale"


def scope_job_config_hash(job: SCOPEJobSpec) -> str:
    payload = asdict(job)
    payload.pop("config_hash")
    payload.pop("data_root")
    payload.pop("output_directory")
    if job.projection_continuation_max_rejections_without_progress is None:
        payload.pop(
            "projection_continuation_max_rejections_without_progress"
        )
    if job.training_local_closure_redistribution == "enabled":
        payload.pop("training_local_closure_redistribution")
    if job.distributional_intervention_gradient_mode == "relative":
        payload.pop("distributional_intervention_gradient_mode")
    if job.projection_input_gauge == "none":
        payload.pop("projection_input_gauge")
    if job.projection_input_max_abs is None:
        payload.pop("projection_input_max_abs")
    if job.projection_input_conditioning == "uniform_graph_scale":
        payload.pop("projection_input_conditioning")
    if job.hard_realization_mode not in {
        "degree_clustering_dclr_feasible",
        "degree_clustering_distributional_dclr_feasible",
    }:
        for name in (
            "hard_local_closure_swap_rounds",
            "hard_local_closure_candidate_edges",
            "local_closure_loss_weight",
            "local_closure_intervention_weight",
        ):
            payload.pop(name)
    return _hash(payload)


@dataclass(frozen=True)
class SCOPEInnerFold:
    fold: int
    train_graph_ids: tuple[str, ...]
    calibration_graph_ids: tuple[str, ...]
    heldout_graph_ids: tuple[str, ...]
    split_hash: str


def build_scope_jobs(
    protocol: SCOPEMechanismProtocol,
    *,
    data_root: Path,
    output_root: Path,
) -> tuple[SCOPEJobSpec, ...]:
    protocol._validate_frozen()
    protocol_digest = scope_protocol_hash(protocol)
    jobs: list[SCOPEJobSpec] = []
    for target in protocol.targets:
        for ratio in protocol.fewshot_ratios:
            for seed in protocol.seeds:
                cell_payload = {"target": target, "ratio": ratio, "seed": seed}
                cell = _hash(cell_payload)
                for method in protocol.methods:
                    directory = Path(output_root) / target / f"ratio_{ratio:.2f}" / f"seed_{seed}" / method
                    job = SCOPEJobSpec(
                        target=target, ratio=ratio, seed=seed, method=method,
                        optimizer_steps=protocol.optimizer_steps, batch_size=protocol.batch_size,
                        learning_rate=protocol.learning_rate, generated_graphs=protocol.generated_graphs,
                        threshold=protocol.strict_threshold,
                        evaluation_degree_width=protocol.evaluation_degree_width,
                        projection_iterations=protocol.projection_iterations,
                        projection_max_iterations=protocol.projection_max_iterations,
                        projection_check_interval=protocol.projection_check_interval,
                        projection_damping=protocol.projection_damping,
                        projection_max_dual_step=protocol.projection_max_dual_step,
                        projection_continuation_min_step=protocol.projection_continuation_min_step,
                        projection_continuation_max_attempts=protocol.projection_continuation_max_attempts,
                        projection_continuation_min_iterations=protocol.projection_continuation_min_iterations,
                        projection_tolerance=protocol.projection_tolerance,
                        hard_realization_mode=protocol.hard_realization_mode,
                        hard_triangle_swap_rounds=protocol.hard_triangle_swap_rounds,
                        hard_triangle_candidate_edges=protocol.hard_triangle_candidate_edges,
                        hard_affinity_swap_rounds=protocol.hard_affinity_swap_rounds,
                        hard_affinity_candidate_edges=protocol.hard_affinity_candidate_edges,
                        data_root=Path(data_root), output_directory=directory,
                        paired_cell_identity=cell, protocol_hash=protocol_digest,
                        config_hash="",
                        hard_local_closure_swap_rounds=protocol.hard_local_closure_swap_rounds,
                        hard_local_closure_candidate_edges=protocol.hard_local_closure_candidate_edges,
                        local_closure_loss_weight=protocol.local_closure_loss_weight,
                        local_closure_intervention_weight=protocol.local_closure_intervention_weight,
                        training_local_closure_redistribution=protocol.training_local_closure_redistribution,
                        projection_continuation_max_rejections_without_progress=(
                            protocol.projection_continuation_max_rejections_without_progress
                        ),
                        distributional_intervention_gradient_mode=(
                            protocol.distributional_intervention_gradient_mode
                        ),
                        projection_input_gauge=protocol.projection_input_gauge,
                        projection_input_max_abs=protocol.projection_input_max_abs,
                        projection_input_conditioning=(
                            protocol.projection_input_conditioning
                        ),
                    )
                    jobs.append(replace(job, config_hash=scope_job_config_hash(job)))
    existing = [job.output_directory for job in jobs if job.output_directory.exists()]
    if existing:
        raise FileExistsError(f"immutable SCOPE output already exists: {existing[0]}")
    return tuple(jobs)


def build_inner_folds(records: Sequence[object], *, seed: int) -> tuple[SCOPEInnerFold, ...]:
    if len(records) < 6:
        raise ValueError("at least six fewshot_train records are required")
    graph_ids: list[str] = []
    for record in records:
        if getattr(record, "role", None) != "fewshot_train":
            raise ValueError("inner folds accept only fewshot_train evidence")
        graph_id = getattr(record, "graph_id", None)
        if not isinstance(graph_id, str) or not graph_id:
            raise ValueError("each evidence record requires a graph_id")
        graph_ids.append(graph_id)
    if len(graph_ids) != len(set(graph_ids)):
        raise ValueError("fewshot_train graph IDs must be unique")
    order = sorted(graph_ids)
    random.Random(seed).shuffle(order)
    partitions = [tuple(order[index::3]) for index in range(3)]
    folds = []
    for index in range(3):
        train = partitions[(index + 2) % 3]
        calibration = partitions[(index + 1) % 3]
        heldout = partitions[index]
        payload = {"seed": seed, "fold": index, "train": train,
                   "calibration": calibration, "heldout": heldout}
        folds.append(SCOPEInnerFold(index, train, calibration, heldout, _hash(payload)))
    return tuple(folds)
