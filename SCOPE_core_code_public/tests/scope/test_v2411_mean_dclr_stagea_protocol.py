from dataclasses import asdict, replace
from pathlib import Path

from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    scope_protocol_hash,
)


ROOT = Path(__file__).resolve().parents[2]

CONFIG = (
    ROOT
    / "configs"
    / "scope_ablation_mean_dclr_stagea_v2411.yaml"
)

NEW_VERSION = (
    "scope-target-only-mechanism-v2.4.11-"
    "ablation-mean-dclr-stage-a"
)

FULL_VERSION = (
    "scope-target-only-mechanism-v2.4.11-"
    "degree-boundary-identifiability-noop"
)


def stage_a() -> SCOPEMechanismProtocol:
    return SCOPEMechanismProtocol.from_yaml(CONFIG)


def canonical_full(
    stage: SCOPEMechanismProtocol,
) -> SCOPEMechanismProtocol:
    full = replace(
        stage,
        protocol_version=FULL_VERSION,
        hard_realization_mode=(
            "degree_clustering_distributional_dclr_feasible"
        ),
    )

    full._validate_frozen()
    return full


def test_stage_a_protocol_is_registered_and_frozen():
    stage = stage_a()

    assert stage.protocol_version == NEW_VERSION

    assert (
        stage.hard_realization_mode
        == "degree_clustering_dclr_feasible"
    )

    assert (
        stage.training_local_closure_redistribution
        == "disabled"
    )

    assert stage.hard_local_closure_swap_rounds == 32
    assert stage.hard_local_closure_candidate_edges == 64

    assert stage.local_closure_loss_weight == 0.10
    assert stage.local_closure_intervention_weight == 0.10

    assert stage.projection_tolerance == 0.002

    assert (
        stage
        .projection_continuation_max_rejections_without_progress
        == 256
    )

    assert stage.optimizer_steps == 1500
    assert stage.batch_size == 8
    assert stage.learning_rate == 0.001
    assert stage.generated_graphs == 64


def test_stage_a_differs_from_full_only_by_mean_representation():
    stage = stage_a()
    full = canonical_full(stage)

    a = asdict(stage)
    f = asdict(full)

    differences = {
        key
        for key in a
        if a[key] != f[key]
    }

    assert differences == {
        "protocol_version",
        "hard_realization_mode",
    }


def test_stage_a_protocol_hash_is_distinct_from_full():
    stage = stage_a()
    full = canonical_full(stage)

    assert scope_protocol_hash(stage) != scope_protocol_hash(full)
