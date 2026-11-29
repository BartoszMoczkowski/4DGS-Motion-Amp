from pathlib import Path

from hex_deform_eval.train_controlled import resolve_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_native_config_has_only_preregistered_control_changes(tmp_path):
    stock = resolve_config(CONFIGS / "stock_short20.yaml", tmp_path / "stock")
    native = resolve_config(CONFIGS / "native_short20.yaml", tmp_path / "native")

    for key in ("no_ds", "no_dr", "no_do", "no_dshs"):
        assert stock["ModelHiddenParams"][key] is False
        assert native["ModelHiddenParams"][key] is True
    for key in ("plane_tv_weight", "time_smoothness_weight", "l1_time_planes"):
        assert stock["ModelHiddenParams"][key] > 0
        assert native["ModelHiddenParams"][key] == 0
    assert stock["OptimizationParams"]["coarse_iterations"] == 3000
    assert native["OptimizationParams"]["coarse_iterations"] == 0
    assert stock["OptimizationParams"]["densify_until_iter"] == 10000
    assert native["OptimizationParams"]["densify_until_iter"] == 0

    for section in ("ModelParams", "PipelineParams"):
        for key in stock[section]:
            if key != "model_path":
                assert stock[section][key] == native[section][key]
    for key in stock["OptimizationParams"]:
        if key not in {"coarse_iterations", "densify_until_iter"}:
            assert stock["OptimizationParams"][key] == native["OptimizationParams"][key]


def test_smoke_override_disables_long_stages(tmp_path):
    resolved = resolve_config(CONFIGS / "stock_short20.yaml", tmp_path, iterations=2)

    assert resolved["OptimizationParams"]["iterations"] == 2
    assert resolved["OptimizationParams"]["coarse_iterations"] == 0
    assert resolved["OptimizationParams"]["densify_until_iter"] == 0
