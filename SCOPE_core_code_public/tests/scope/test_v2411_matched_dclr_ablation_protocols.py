from dataclasses import asdict, replace
from pathlib import Path

from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    scope_protocol_hash,
)


FULL_VERSION = (
    "scope-target-only-mechanism-"
    "v2.4.11-degree-boundary-identifiability-noop"
)

GLOBAL_VERSION = (
    "scope-target-only-mechanism-"
    "v2.4.11-ablation-global-transitivity"
)

MEAN_VERSION = (
    "scope-target-only-mechanism-"
    "v2.4.11-ablation-mean-dclr"
)

EXPECTED_FULL_HASH = (
    "49b84225c32ab2083f5394ee60ebda2"
    "a8f88b1d627e55d66cee42e6fc5061005"
)


def full():
    return SCOPEMechanismProtocol.from_yaml(
        Path(
            "configs/"
            "scope_target_only_v2411.yaml"
        )
    )


def global_ablation():
    return SCOPEMechanismProtocol.from_yaml(
        Path(
            "configs/"
            "scope_ablation_global_v2411.yaml"
        )
    )


def mean_ablation():
    return SCOPEMechanismProtocol.from_yaml(
        Path(
            "configs/"
            "scope_ablation_mean_dclr_v2411.yaml"
        )
    )


def test_full_v2411_identity_is_unchanged():
    p = full()

    assert p.protocol_version == FULL_VERSION
    assert scope_protocol_hash(p) == EXPECTED_FULL_HASH

    assert p.projection_tolerance == 0.002

    assert (
        p.projection_continuation_max_rejections_without_progress
        == 256
    )


def test_global_ablation_is_exact_v2411_except_mechanism():
    f = asdict(full())
    a = asdict(global_ablation())

    differences = {
        key
        for key in f
        if f[key] != a[key]
    }

    assert differences == {
        "protocol_version",
        "hard_realization_mode",
        "hard_local_closure_swap_rounds",
        "local_closure_loss_weight",
        "local_closure_intervention_weight",
    }

    assert a["protocol_version"] == GLOBAL_VERSION
    assert a["projection_tolerance"] == 0.002

    assert (
        a[
            "projection_continuation_max_rejections_without_progress"
        ]
        == 256
    )

    assert (
        a["hard_realization_mode"]
        == "degree_clustering_feasible"
    )

    assert a["hard_local_closure_swap_rounds"] == 0
    assert a["local_closure_loss_weight"] == 0.0
    assert a["local_closure_intervention_weight"] == 0.0

    assert (
        a["training_local_closure_redistribution"]
        == "disabled"
    )


def test_mean_ablation_is_exact_v2411_except_mean_dclr_mechanism():
    f = asdict(full())
    a = asdict(mean_ablation())

    differences = {
        key
        for key in f
        if f[key] != a[key]
    }

    assert differences == {
        "protocol_version",
        "hard_realization_mode",
        "training_local_closure_redistribution",
    }

    assert a["protocol_version"] == MEAN_VERSION
    assert a["projection_tolerance"] == 0.002

    assert (
        a[
            "projection_continuation_max_rejections_without_progress"
        ]
        == 256
    )

    assert (
        a["hard_realization_mode"]
        == "degree_clustering_dclr_feasible"
    )

    assert a["hard_local_closure_swap_rounds"] == 32
    assert a["local_closure_loss_weight"] == 0.10
    assert a["local_closure_intervention_weight"] == 0.10

    assert (
        a["training_local_closure_redistribution"]
        == "enabled"
    )


def test_ablation_protocol_hashes_are_distinct():
    hashes = {
        scope_protocol_hash(full()),
        scope_protocol_hash(global_ablation()),
        scope_protocol_hash(mean_ablation()),
    }

    assert len(hashes) == 3
