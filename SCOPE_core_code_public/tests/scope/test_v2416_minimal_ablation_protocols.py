from dataclasses import asdict
from pathlib import Path

import pytest

from topogenfound.scope.decoder import SCOPEConfig
from topogenfound.scope.hard_projection import HardProjectionConfig
from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    scope_protocol_hash,
)
from topogenfound.scope.trainer import SCOPETrainingConfig, _model_identity


ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = ROOT / "configs"

FULL_VERSION = (
    "scope-target-only-mechanism-"
    "v2.4.16-elementwise-clipped-distributional-intervention"
)
FULL_HASH = (
    "3b501d9d1708a3c079738e59cc19c486"
    "a10f7f956c1f6375f51433495c4c08dd"
)

VARIANTS = {
    "no_clustering_realization": {
        "config": "scope_ablation_no_clustering_v2416.yaml",
        "version": (
            "scope-target-only-mechanism-"
            "v2.4.16-ablation-no-clustering-aware-realization"
        ),
        "differences": {
            "protocol_version",
            "hard_realization_mode",
            "hard_local_closure_swap_rounds",
            "local_closure_loss_weight",
            "local_closure_intervention_weight",
            "distributional_intervention_gradient_mode",
        },
        "mechanism": {
            "hard_realization_mode": "degree_feasible",
            "hard_local_closure_swap_rounds": 0,
            "local_closure_loss_weight": 0.0,
            "local_closure_intervention_weight": 0.0,
            "training_local_closure_redistribution": "disabled",
            "distributional_intervention_gradient_mode": "relative",
        },
    },
    "global_transitivity": {
        "config": "scope_ablation_global_v2416.yaml",
        "version": (
            "scope-target-only-mechanism-"
            "v2.4.16-ablation-global-transitivity"
        ),
        "differences": {
            "protocol_version",
            "hard_realization_mode",
            "hard_local_closure_swap_rounds",
            "local_closure_loss_weight",
            "local_closure_intervention_weight",
            "distributional_intervention_gradient_mode",
        },
        "mechanism": {
            "hard_realization_mode": "degree_clustering_feasible",
            "hard_local_closure_swap_rounds": 0,
            "local_closure_loss_weight": 0.0,
            "local_closure_intervention_weight": 0.0,
            "training_local_closure_redistribution": "disabled",
            "distributional_intervention_gradient_mode": "relative",
        },
    },
    "mean_dclr": {
        "config": "scope_ablation_mean_dclr_v2416.yaml",
        "version": (
            "scope-target-only-mechanism-"
            "v2.4.16-ablation-mean-dclr"
        ),
        "differences": {
            "protocol_version",
            "hard_realization_mode",
            "distributional_intervention_gradient_mode",
        },
        "mechanism": {
            "hard_realization_mode": "degree_clustering_dclr_feasible",
            "hard_local_closure_swap_rounds": 32,
            "local_closure_loss_weight": 0.10,
            "local_closure_intervention_weight": 0.10,
            "training_local_closure_redistribution": "disabled",
            "distributional_intervention_gradient_mode": "relative",
        },
    },
}


def load(name: str) -> SCOPEMechanismProtocol:
    return SCOPEMechanismProtocol.from_yaml(CONFIG_ROOT / name)


def test_full_v2416_identity_remains_frozen() -> None:
    full = load("scope_target_only_v2416_elementwise_projection_clip.yaml")

    assert full.protocol_version == FULL_VERSION
    assert scope_protocol_hash(full) == FULL_HASH


@pytest.mark.parametrize("case", VARIANTS.values(), ids=VARIANTS)
def test_v2416_ablation_changes_only_registered_mechanism_fields(case) -> None:
    full = asdict(
        load("scope_target_only_v2416_elementwise_projection_clip.yaml")
    )
    ablation = asdict(load(case["config"]))

    differences = {
        name for name, value in full.items() if ablation[name] != value
    }

    assert ablation["protocol_version"] == case["version"]
    assert differences == case["differences"]
    for name, expected in case["mechanism"].items():
        assert ablation[name] == expected


def test_v2416_ablation_protocol_hashes_are_distinct() -> None:
    protocols = [
        load("scope_target_only_v2416_elementwise_projection_clip.yaml"),
        *(load(case["config"]) for case in VARIANTS.values()),
    ]

    assert len({scope_protocol_hash(protocol) for protocol in protocols}) == 4


@pytest.mark.parametrize(
    ("mode", "schema", "family"),
    (
        (
            "degree_feasible",
            14,
            "scope_v2_4_16_ablation_no_clustering_aware_realization",
        ),
        (
            "degree_clustering_feasible",
            15,
            "scope_v2_4_16_ablation_global_transitivity",
        ),
        (
            "degree_clustering_dclr_feasible",
            16,
            "scope_v2_4_16_ablation_mean_dclr_train_stage_a",
        ),
    ),
)
def test_v2416_ablation_checkpoint_identity_is_explicit(
    mode: str,
    schema: int,
    family: str,
) -> None:
    config = SCOPETrainingConfig(
        target_dataset="DHFR",
        model=SCOPEConfig(
            projection_input_gauge="node_additive_zero_row",
            projection_input_max_abs=16.0,
            projection_input_conditioning="elementwise_clamp",
            hard_projection=HardProjectionConfig(mode=mode),
        ),
        training_local_closure_redistribution=False,
        distributional_intervention_gradient_mode="relative",
    )

    assert _model_identity(config) == (schema, family)
