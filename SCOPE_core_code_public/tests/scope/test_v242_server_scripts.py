from pathlib import Path


def test_v242_dev_smoke_is_restricted_to_two_frozen_development_cells() -> None:
    text = Path("server/run_scope_v242_dev_smoke.sh").read_text()
    assert 'CONFIG="configs/scope_target_only_v242.yaml"' in text
    assert 'run_cell "MSRC_21C" "msrc_21c_r010_s42"' in text
    assert 'run_cell "AIDS" "aids_r010_s42"' in text
    assert 'run_cell "PTC_FR"' not in text
    assert 'PTC_FR=FORBIDDEN_BEFORE_FREEZE' in text
    assert '--ratio 0.10' in text
    assert '--seed 42' in text
    assert '--method scope_target_only' in text


def test_v242_verifier_freezes_all_protocol_hashes_and_distributional_identity() -> None:
    text = Path("verify_v242_patch.sh").read_text()
    for wanted in (
        "ab3c4d868f81568b950532397e88033487eb064b34fa56e35f58d9a6b12c127c",
        "10e9d20c195ac58933b09ed628f5bcfb671f9a83c2edcc884025a7ca11fbb4a9",
        "89f776621debd1fcf33e35e9d46926d38db7fe54ffb763d353712e9bfb303d7c",
        "50617d6db5821153938bace6a3d6e5d714a68a7e8dcce02c22dc9b05ab872465",
        "scope_v2_4_2_distributional_dclr",
        "scope-v2.4.2-distributional-cdf-local-delta-v1",
    ):
        assert wanted in text
