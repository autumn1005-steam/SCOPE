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
    / "ptc_fr_r010_s43_projection_pathological.pt"
)


def _load():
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


def test_cell28_fixture_matches_formal_seed43_failure():
    packet, config = _load()

    # The schema string still contains "cell26" because the diagnostic
    # capture utility was cloned from the Cell26 utility. Preserve packet
    # bytes unchanged; identify the formal case from its actual metadata.
    assert packet["target"] == "PTC_FR"
    assert packet["ratio"] == 0.10
    assert packet["seed"] == 43
    assert packet["method"] == "scope_target_only"

    assert packet["projection_call_index"] == 3361
    assert packet["trainer_step_before_update"] == 560
    assert packet["trainer_lineno"] == 336

    assert config.tolerance == 1e-3

    residual = float(packet["error_residual"].max())

    assert residual > config.tolerance
    assert abs(
        residual - 0.0010159015655517578
    ) < 1e-12


def test_v244_solves_independent_cell28_pathological_packet():
    packet, config = _load()

    assert config.tolerance == 1e-3

    projection = SymmetricDegreeProjection(config)

    result = projection(
        packet["raw_logits"].float(),
        packet["target_degrees"].float(),
        packet["node_mask"].bool(),
    )

    assert bool(result.converged.all())

    residual = float(
        result.max_degree_residual.max().detach().cpu()
    )

    assert residual <= config.tolerance

    # At least one row in this formal batch must exercise the
    # continuation fallback; otherwise the regression is not testing
    # the pathological numerical route we intended.
    assert bool(result.used_continuation.any())
