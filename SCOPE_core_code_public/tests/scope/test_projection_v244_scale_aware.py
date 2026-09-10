from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import torch

from topogenfound.scope.projection import (
    ProjectionConfig,
    SymmetricDegreeProjection,
)


FIXTURE = (
    Path(__file__).parent
    / "fixtures"
    / "ptc_fr_r010_s42_projection_pathological.pt"
)


def _load_fixture():
    packet = torch.load(
        FIXTURE,
        map_location="cpu",
        weights_only=False,
    )

    allowed = {field.name for field in fields(ProjectionConfig)}

    config = ProjectionConfig(
        **{
            key: value
            for key, value in packet["projection_config"].items()
            if key in allowed
        }
    )

    return packet, config


def test_fixture_is_exact_formal_cell26_failure():
    packet, config = _load_fixture()

    assert packet["target"] == "PTC_FR"
    assert packet["ratio"] == 0.10
    assert packet["seed"] == 42
    assert packet["method"] == "scope_target_only"

    assert packet["projection_call_index"] == 3533
    assert packet["trainer_step_before_update"] == 588
    assert packet["trainer_lineno"] == 356

    assert config.tolerance == 1e-3

    recorded = packet["error_residual"]

    assert float(recorded[0]) > config.tolerance

    assert abs(
        float(recorded[0]) - 0.0010633468627929688
    ) < 1e-12


def test_ptc_fr_pathological_projection_reaches_true_logits():
    """
    v2.4.4 regression contract.

    The original formal Cell26 projection input must converge at the
    unchanged true raw logits and unchanged degree tolerance.

    No tolerance relaxation and no change to the projection target are
    permitted.
    """

    packet, config = _load_fixture()

    assert config.tolerance == 1e-3

    projection = SymmetricDegreeProjection(config)

    raw_logits = packet["raw_logits"][0:1].float()
    target_degrees = packet["target_degrees"][0:1].float()
    node_mask = packet["node_mask"][0:1].bool()

    result = projection(
        raw_logits,
        target_degrees,
        node_mask,
    )

    assert bool(result.converged.all())

    residual = float(
        result.max_degree_residual.max().detach().cpu()
    )

    assert residual <= 1e-3
    assert bool(result.used_continuation.any())
