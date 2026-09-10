from pathlib import Path

import torch

from topogenfound.data.graph_batch import GraphRecord
from topogenfound.scope.decoder import SCOPEConfig
from topogenfound.scope.hard_projection import HardProjectionConfig
from topogenfound.scope.projection import ProjectionConfig
from topogenfound.scope.trainer import SCOPETrainingConfig, SCOPEDecoderTrainer, load_scope_checkpoint


def _records():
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
        records.append(GraphRecord(adjacency, torch.ones(7, 1), "MUTAG", f"MUTAG:v242:{index}"))
    return records


def test_v242_training_skips_hard_distributional_stage_b_and_keeps_distributional_gradient(tmp_path: Path, monkeypatch):
    from topogenfound.scope import hard_projection as hp

    def forbidden(*args, **kwargs):
        raise AssertionError("Distributional DCLR Stage-B must not execute during v2.4.2 training")

    monkeypatch.setattr(
        hp, "_degree_preserving_distributional_local_closure_redistribution", forbidden
    )
    config = SCOPETrainingConfig(
        target_dataset="MUTAG", optimizer_steps=1, batch_size=2,
        learning_rate=1e-3, seed=42,
        training_local_closure_redistribution=False,
        model=SCOPEConfig(
            max_nodes=7, node_noise_dim=4, context_dim=8,
            node_hidden_dim=8, pair_hidden_dim=12,
            projection=ProjectionConfig(iterations=64, tolerance=2e-3),
            hard_projection=HardProjectionConfig(
                mode="degree_clustering_distributional_dclr_feasible",
                local_closure_swap_rounds=2,
                local_closure_candidate_edges=32,
            ),
        ),
    )
    path = tmp_path / "scope_v242.pt"
    result = SCOPEDecoderTrainer(config, checkpoint_path=path).fit(
        _records(), role="fewshot_train", resume_from=None
    )
    payload = load_scope_checkpoint(path)
    assert payload["schema_version"] == 11
    assert payload["model_family"] == "scope_v2_4_2_distributional_dclr"
    assert result.trace[0]["local_closure"] >= 0.0
    assert result.trace[0]["grad_local_closure_profile"] > 0.0


def test_v242_protocol_is_new_while_all_old_hashes_stay_frozen(tmp_path: Path):
    from topogenfound.scope.protocol import SCOPEMechanismProtocol, build_scope_jobs, scope_protocol_hash

    v233 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only.yaml"))
    v24 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only_v24.yaml"))
    v241 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only_v241.yaml"))
    v242 = SCOPEMechanismProtocol.from_yaml(Path("configs/scope_target_only_v242.yaml"))
    assert scope_protocol_hash(v233) == "ab3c4d868f81568b950532397e88033487eb064b34fa56e35f58d9a6b12c127c"
    assert scope_protocol_hash(v24) == "10e9d20c195ac58933b09ed628f5bcfb671f9a83c2edcc884025a7ca11fbb4a9"
    assert scope_protocol_hash(v241) == "89f776621debd1fcf33e35e9d46926d38db7fe54ffb763d353712e9bfb303d7c"
    assert scope_protocol_hash(v242) == "50617d6db5821153938bace6a3d6e5d714a68a7e8dcce02c22dc9b05ab872465"
    assert v242.protocol_version == "scope-target-only-mechanism-v2.4.2-distributional-dclr"
    assert v242.hard_realization_mode == "degree_clustering_distributional_dclr_feasible"
    assert v242.training_local_closure_redistribution == "disabled"
    jobs = build_scope_jobs(v242, data_root=Path("data/tu"), output_root=tmp_path / "v242")
    assert all(job.hard_realization_mode == "degree_clustering_distributional_dclr_feasible" for job in jobs)
