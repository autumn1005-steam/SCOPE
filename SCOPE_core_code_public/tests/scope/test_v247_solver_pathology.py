from pathlib import Path
import torch

from topogenfound.scope.projection import ProjectionConfig, SymmetricDegreeProjection

FIXTURE = Path(__file__).parent / "fixtures" / "v247_nci_h23_seed43_step575_row0.pt"


def load_fixture():
    return torch.load(FIXTURE, map_location="cpu", weights_only=True)


def test_v247_terminal_continuation_rescue_converges_captured_nci_pathology():
    payload = load_fixture()
    assert payload["source_packet_sha256"] == (
        "c481f1a88e19f33c7eb76222abe8dfa13631ae601b4eb22069dbc38078b6be4d"
    )
    assert payload["source_step"] == 575
    assert payload["source_role"] == "forward_residual_changed"
    assert payload["graph_id"] == "NCI-H23:16392"

    solver = SymmetricDegreeProjection(
        ProjectionConfig(**payload["projection_config"])
    )
    result = solver(
        payload["raw_logits"],
        payload["target_degrees"],
        payload["node_mask"],
    )

    assert bool(result.converged.all())
    assert float(result.max_degree_residual.max()) <= 0.002
    assert bool(result.used_continuation[0])
    assert bool(result.used_full_hessian_warm_start[0])
    assert int(result.full_hessian_warm_start_steps[0]) >= 1


def test_v247_captured_pathology_retains_finite_backward_path():
    payload = load_fixture()
    raw_logits = payload["raw_logits"].clone().requires_grad_(True)

    solver = SymmetricDegreeProjection(
        ProjectionConfig(**payload["projection_config"])
    )
    result = solver(
        raw_logits,
        payload["target_degrees"],
        payload["node_mask"],
    )

    result.probabilities.square().sum().backward()
    assert raw_logits.grad is not None
    assert bool(torch.isfinite(raw_logits.grad).all())
