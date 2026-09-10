from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.scope.objective import (
    _gradient_conditioned_relative_response,
)
from topogenfound.scope.decoder import (
    SCOPEConfig,
    _canonicalize_node_additive_projection_gauge,
    _condition_projection_input_contrast,
)
from topogenfound.scope.hard_projection import HardProjectionConfig
from topogenfound.scope.projection import ProjectionConfig
from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    build_scope_jobs,
    scope_protocol_hash,
)
from topogenfound.scope.trainer import (
    SCOPETrainingConfig,
    SCOPEDecoderTrainer,
    _model_identity,
    load_scope_checkpoint,
    scope_training_config_hash,
)


V2414_CONFIG = Path(
    "configs/scope_target_only_v2414_unseen_frankenstein_dhfr.yaml"
)
V2415_CONFIG = Path(
    "configs/scope_target_only_v2415_gradient_conditioned_intervention.yaml"
)
V2416_CONFIG = Path(
    "configs/scope_target_only_v2416_elementwise_projection_clip.yaml"
)
V2414_HASH = "146d99d5519aa8ebe6dcdde5ac83c9898da61e26da6adc777fc70a807b17e488"
LEGACY_TRAIN_HASH = "feba9354a6bd9d86f67e2ffe424f750258337f3f445d1cc61308ae40fa762769"


def test_conditioned_response_preserves_forward_value_and_removes_shift_amplification() -> None:
    target_shift = torch.tensor([0.1], dtype=torch.float64)

    legacy_generated = torch.tensor([0.04], dtype=torch.float64, requires_grad=True)
    legacy_numerator = torch.sum(legacy_generated * target_shift)
    denominator = torch.sum(target_shift.square())
    legacy = _gradient_conditioned_relative_response(
        legacy_numerator,
        denominator,
        mode="relative",
    )

    conditioned_generated = legacy_generated.detach().clone().requires_grad_(True)
    conditioned_numerator = torch.sum(conditioned_generated * target_shift)
    conditioned = _gradient_conditioned_relative_response(
        conditioned_numerator,
        denominator,
        mode="absolute_alignment_surrogate",
    )

    assert torch.equal(conditioned, legacy)
    assert legacy.item() == pytest.approx(0.4)

    legacy.backward()
    conditioned.backward()
    assert legacy_generated.grad is not None
    assert conditioned_generated.grad is not None
    assert legacy_generated.grad.item() == pytest.approx(10.0)
    assert conditioned_generated.grad.item() == pytest.approx(0.1)


def test_conditioned_response_rejects_unknown_gradient_mode() -> None:
    with pytest.raises(ValueError, match="gradient mode"):
        _gradient_conditioned_relative_response(
            torch.tensor(0.1),
            torch.tensor(0.01),
            mode="unregistered",
        )


def test_projection_gauge_canonicalization_is_invariant_to_node_additive_logits() -> None:
    raw = torch.tensor(
        [[
            [0.0, 0.4, -0.2, 0.7],
            [0.4, 0.0, 0.3, -0.5],
            [-0.2, 0.3, 0.0, 0.1],
            [0.7, -0.5, 0.1, 0.0],
        ]],
        dtype=torch.float64,
    )
    node_mask = torch.ones((1, 4), dtype=torch.bool)
    potentials = torch.tensor([[12.0, -7.0, 3.0, 20.0]], dtype=torch.float64)
    shifted = raw + potentials[:, :, None] + potentials[:, None, :]
    shifted.diagonal(dim1=1, dim2=2).zero_()

    canonical = _canonicalize_node_additive_projection_gauge(raw, node_mask)
    shifted_canonical = _canonicalize_node_additive_projection_gauge(
        shifted,
        node_mask,
    )

    assert torch.allclose(canonical, shifted_canonical, atol=1e-12, rtol=0.0)
    assert torch.allclose(
        canonical.sum(dim=-1),
        torch.zeros((1, 4), dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )


def test_projection_gauge_canonicalization_masks_padding_and_handles_two_nodes() -> None:
    raw = torch.tensor(
        [[
            [0.0, 50.0, 99.0],
            [50.0, 0.0, -99.0],
            [99.0, -99.0, 0.0],
        ]],
        dtype=torch.float64,
    )
    node_mask = torch.tensor([[True, True, False]])
    canonical = _canonicalize_node_additive_projection_gauge(raw, node_mask)
    assert torch.equal(canonical, torch.zeros_like(canonical))


def test_projection_contrast_conditioner_is_exact_noop_below_bound() -> None:
    raw = torch.tensor(
        [[
            [0.0, 8.0, -4.0],
            [8.0, 0.0, 3.0],
            [-4.0, 3.0, 0.0],
        ]],
        dtype=torch.float64,
    )
    node_mask = torch.ones((1, 3), dtype=torch.bool)

    conditioned = _condition_projection_input_contrast(raw, node_mask, 16.0)

    assert torch.equal(conditioned, raw)


def test_projection_contrast_conditioner_uniformly_bounds_each_graph() -> None:
    raw = torch.tensor(
        [[
            [0.0, 64.0, -32.0, 99.0],
            [64.0, 0.0, 16.0, -99.0],
            [-32.0, 16.0, 0.0, 99.0],
            [99.0, -99.0, 99.0, 0.0],
        ]],
        dtype=torch.float64,
    )
    node_mask = torch.tensor([[True, True, True, False]])

    conditioned = _condition_projection_input_contrast(raw, node_mask, 16.0)
    active = torch.tensor(
        [[[False, True, True, False],
          [True, False, True, False],
          [True, True, False, False],
          [False, False, False, False]]]
    )

    assert conditioned[active].abs().max().item() == pytest.approx(16.0)
    assert torch.equal(torch.sign(conditioned[active]), torch.sign(raw[active]))
    assert torch.allclose(
        conditioned[active] / raw[active],
        torch.full_like(conditioned[active], 0.25),
    )
    assert torch.equal(conditioned[~active], torch.zeros_like(conditioned[~active]))


def test_elementwise_projection_clip_preserves_unsaturated_contrast() -> None:
    raw = torch.tensor(
        [[
            [0.0, 64.0, -32.0],
            [64.0, 0.0, 8.0],
            [-32.0, 8.0, 0.0],
        ]],
        dtype=torch.float64,
        requires_grad=True,
    )
    node_mask = torch.ones((1, 3), dtype=torch.bool)

    conditioned = _condition_projection_input_contrast(
        raw,
        node_mask,
        16.0,
        conditioning="elementwise_clamp",
    )

    expected = torch.tensor(
        [[
            [0.0, 16.0, -16.0],
            [16.0, 0.0, 8.0],
            [-16.0, 8.0, 0.0],
        ]],
        dtype=torch.float64,
    )
    assert torch.equal(conditioned, expected)

    conditioned.sum().backward()
    assert raw.grad is not None
    assert raw.grad[0, 0, 1].item() == 0.0
    assert raw.grad[0, 1, 2].item() == 1.0


@pytest.mark.parametrize("bound", [0.0, -1.0, float("inf"), float("nan")])
def test_projection_contrast_bound_must_be_positive_and_finite(bound: float) -> None:
    with pytest.raises(ValueError, match="projection input max abs"):
        SCOPEConfig(projection_input_max_abs=bound)


def test_v2414_and_default_training_identities_remain_frozen() -> None:
    legacy_protocol = SCOPEMechanismProtocol.from_yaml(V2414_CONFIG)
    legacy_training = SCOPETrainingConfig(target_dataset="MUTAG")

    assert scope_protocol_hash(legacy_protocol) == V2414_HASH
    assert scope_training_config_hash(legacy_training) == LEGACY_TRAIN_HASH
    assert legacy_protocol.distributional_intervention_gradient_mode == "relative"
    assert legacy_training.distributional_intervention_gradient_mode == "relative"
    assert legacy_protocol.projection_input_max_abs is None
    assert legacy_training.model.projection_input_max_abs is None


def test_v2415_protocol_changes_only_gradient_mode_and_builds_same_cells(
    tmp_path: Path,
) -> None:
    legacy = SCOPEMechanismProtocol.from_yaml(V2414_CONFIG)
    conditioned = SCOPEMechanismProtocol.from_yaml(V2415_CONFIG)

    legacy_payload = asdict(legacy)
    conditioned_payload = asdict(conditioned)
    legacy_payload.pop("protocol_version")
    conditioned_payload.pop("protocol_version")
    assert conditioned_payload == {
        **legacy_payload,
        "distributional_intervention_gradient_mode": (
            "absolute_alignment_surrogate"
        ),
        "projection_input_gauge": "node_additive_zero_row",
        "projection_input_max_abs": 16.0,
    }
    assert scope_protocol_hash(conditioned) != scope_protocol_hash(legacy)

    jobs = build_scope_jobs(
        conditioned,
        data_root=Path("data/tu"),
        output_root=tmp_path / "v2415",
    )
    assert len(jobs) == 24
    assert {
        job.distributional_intervention_gradient_mode for job in jobs
    } == {"absolute_alignment_surrogate"}
    assert {job.projection_input_gauge for job in jobs} == {
        "node_additive_zero_row"
    }
    assert {job.projection_input_max_abs for job in jobs} == {16.0}
    assert all(job.optimizer_steps == 1500 for job in jobs)
    assert all(job.projection_tolerance == 0.002 for job in jobs)


def test_v2416_protocol_adds_only_elementwise_projection_clip(
    tmp_path: Path,
) -> None:
    scaled = SCOPEMechanismProtocol.from_yaml(V2415_CONFIG)
    clipped = SCOPEMechanismProtocol.from_yaml(V2416_CONFIG)

    scaled_payload = asdict(scaled)
    clipped_payload = asdict(clipped)
    scaled_payload.pop("protocol_version")
    clipped_payload.pop("protocol_version")
    assert clipped_payload == {
        **scaled_payload,
        "projection_input_conditioning": "elementwise_clamp",
    }

    jobs = build_scope_jobs(
        clipped,
        data_root=Path("data/tu"),
        output_root=tmp_path / "v2416",
    )
    assert len(jobs) == 24
    assert {job.projection_input_conditioning for job in jobs} == {
        "elementwise_clamp"
    }


def test_conditioned_training_has_distinct_checkpoint_identity() -> None:
    conditioned = SCOPETrainingConfig(
        target_dataset="MUTAG",
        model=SCOPEConfig(
            projection_input_gauge="node_additive_zero_row",
            projection_input_max_abs=16.0,
            hard_projection=HardProjectionConfig(
                mode="degree_clustering_distributional_dclr_feasible"
            )
        ),
        distributional_intervention_gradient_mode=(
            "absolute_alignment_surrogate"
        ),
    )
    assert _model_identity(conditioned) == (
        12,
        "scope_v2_4_15_gradient_conditioned_distributional_intervention",
    )
    assert scope_training_config_hash(conditioned) != LEGACY_TRAIN_HASH


def test_elementwise_clipped_training_has_distinct_checkpoint_identity() -> None:
    clipped = SCOPETrainingConfig(
        target_dataset="MUTAG",
        model=SCOPEConfig(
            projection_input_gauge="node_additive_zero_row",
            projection_input_max_abs=16.0,
            projection_input_conditioning="elementwise_clamp",
            hard_projection=HardProjectionConfig(
                mode="degree_clustering_distributional_dclr_feasible"
            ),
        ),
        distributional_intervention_gradient_mode=(
            "absolute_alignment_surrogate"
        ),
    )
    assert _model_identity(clipped) == (
        13,
        "scope_v2_4_16_elementwise_clipped_distributional_intervention",
    )


def test_training_config_rejects_unknown_gradient_mode() -> None:
    with pytest.raises(ValueError, match="gradient mode"):
        SCOPETrainingConfig(
            target_dataset="MUTAG",
            distributional_intervention_gradient_mode="unregistered",
        )


@pytest.mark.parametrize(
    ("conditioning", "expected_schema", "expected_family"),
    [
        (
            "uniform_graph_scale",
            12,
            "scope_v2_4_15_gradient_conditioned_distributional_intervention",
        ),
        (
            "elementwise_clamp",
            13,
            "scope_v2_4_16_elementwise_clipped_distributional_intervention",
        ),
    ],
)
def test_conditioned_trainer_routes_mode_and_writes_distinct_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    conditioning: str,
    expected_schema: int,
    expected_family: str,
) -> None:
    from topogenfound.scope import trainer as trainer_module

    edges = [
        (0, 1), (0, 2), (0, 3), (0, 6),
        (1, 3), (1, 4), (1, 5), (1, 6),
        (2, 5), (2, 6), (3, 6), (4, 5), (5, 6),
    ]
    records = []
    for index in range(2):
        adjacency = torch.zeros(7, 7)
        for left, right in edges:
            adjacency[left, right] = adjacency[right, left] = 1.0
        records.append(
            GraphRecord(
                adjacency,
                torch.ones(7, 1),
                "MUTAG",
                f"MUTAG:v2415:{index}",
            )
        )

    observed_modes: list[str] = []
    original_objective = trainer_module.scope_objective

    def observed_objective(*args, **kwargs):
        observed_modes.append(
            kwargs["distributional_intervention_gradient_mode"]
        )
        return original_objective(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "scope_objective", observed_objective)
    config = SCOPETrainingConfig(
        target_dataset="MUTAG",
        optimizer_steps=1,
        batch_size=2,
        learning_rate=1e-3,
        seed=42,
        training_local_closure_redistribution=False,
        distributional_intervention_gradient_mode=(
            "absolute_alignment_surrogate"
        ),
        model=SCOPEConfig(
            max_nodes=7,
            node_noise_dim=4,
            context_dim=8,
            node_hidden_dim=8,
            pair_hidden_dim=12,
            projection_input_gauge="node_additive_zero_row",
            projection_input_max_abs=16.0,
            projection_input_conditioning=conditioning,
            projection=ProjectionConfig(iterations=64, tolerance=2e-3),
            hard_projection=HardProjectionConfig(
                mode="degree_clustering_distributional_dclr_feasible",
                local_closure_swap_rounds=2,
                local_closure_candidate_edges=32,
            ),
        ),
    )
    path = tmp_path / "conditioned.pt"
    SCOPEDecoderTrainer(config, checkpoint_path=path).fit(
        records,
        role="fewshot_train",
        resume_from=None,
    )

    payload = load_scope_checkpoint(path)
    assert observed_modes == ["absolute_alignment_surrogate"]
    assert payload["schema_version"] == expected_schema
    assert payload["model_family"] == expected_family
