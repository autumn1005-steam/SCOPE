from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest
import torch

from topogenfound.scope.projection import (
    ProjectionConfig,
    SymmetricDegreeProjection,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures"

CASES = [
    (
        "cell26_seed42",
        FIXTURE_DIR
        / "ptc_fr_r010_s42_projection_pathological.pt",
        917,
    ),
    (
        "cell28_seed43",
        FIXTURE_DIR
        / "ptc_fr_r010_s43_projection_pathological.pt",
        453,
    ),
]


def _load(path: Path):
    packet = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    allowed = {
        field.name
        for field in fields(ProjectionConfig)
    }

    config = ProjectionConfig(
        **{
            key: value
            for key, value
            in packet["projection_config"].items()
            if key in allowed
        }
    )

    return packet, config


@pytest.mark.parametrize(
    "name,fixture,legacy_stage_count",
    CASES,
)
def test_predictor_corrector_bounds_pathological_stage_count(
    name: str,
    fixture: Path,
    legacy_stage_count: int,
):
    """
    v2.4.4 predictor-corrector numerical-performance contract.

    Scientific quantities remain frozen:
      * same raw logits
      * same target degrees
      * same node mask
      * same projection objective
      * same tolerance = 1e-3
      * final solve must still reach true logits (lambda=1)

    The repair must reduce pathological continuation path length rather
    than merely allowing hundreds of tiny continuation stages.
    """

    packet, config = _load(fixture)

    assert config.tolerance == 1e-3

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    projection = SymmetricDegreeProjection(
        config
    ).to(device)

    raw = packet["raw_logits"].to(device)
    target = packet["target_degrees"].to(device)
    mask = packet["node_mask"].to(device)

    with torch.no_grad():
        result = projection(
            raw,
            target,
            mask,
        )

    assert bool(result.converged.all())

    residual = float(
        result.max_degree_residual
        .max()
        .detach()
        .cpu()
    )

    assert residual <= config.tolerance

    stages = (
        result.continuation_stages
        .detach()
        .cpu()
    )

    max_stages = int(stages.max())

    print()
    print(
        f"{name}: "
        f"device={device} "
        f"max_stages={max_stages} "
        f"stages={stages.tolist()} "
        f"residual={residual:.9g}"
    )

    # Sanity guard: these fixtures must still represent the expensive
    # v2.4.4 scale-aware continuation cases discovered before the
    # predictor-corrector repair.
    assert legacy_stage_count > 64

    # Predictor-corrector acceptance contract.
    assert max_stages <= 64, (
        f"{name}: predictor-corrector path remains too long: "
        f"{max_stages} accepted continuation stages > 64"
    )
