import json

import numpy as np

from hex_deform_eval.evaluate import camera_times, compute_recovery, region_image_metrics


def _motion():
    return {
        "frequency_hz": 5.690745121784875,
        "amplitude_3d_m": 0.00047713469589976635,
        "axis": [-0.27563735581699905, 0.9612616959383189, 0.0],
        "phase_deg": 0.0,
    }


def test_camera_times_match_loader_and_physical_time(tmp_path):
    motion = _motion() | {"frame_count": 20}
    offsets = {
        "fps": 20.0,
        "reference_camera": "cam01",
        "offsets_s": {f"cam{i:02d}": 0.0 for i in range(1, 11)}
        | {"cam02": 0.02},
        "drift_s_per_s": {"cam03": 0.001},
    }
    (tmp_path / "gt_motion_info.json").write_text(json.dumps(motion))
    (tmp_path / "offsets.json").write_text(json.dumps(offsets))
    (tmp_path / "scene_scale.json").write_text(json.dumps({"total_scale": 8.0}))

    short = camera_times(tmp_path)
    full_normalization = camera_times(tmp_path, image_length=164)

    assert np.allclose(short["reference_physical"], np.arange(20) / 20.0)
    assert np.allclose(short["physical"][1], np.arange(20) / 20.0 + 0.02)
    assert np.allclose(short["normalized"][1], (np.arange(20) + 0.4) / 20.0)
    assert np.allclose(full_normalization["physical"], short["physical"])
    assert np.allclose(full_normalization["normalized"][1], (np.arange(20) + 0.4) / 164.0)


def test_exact_rigid_phasor_passes():
    motion = _motion()
    scale = 8.29425932005073
    times = np.arange(20) / 20.003929910241613
    axis = np.asarray(motion["axis"])
    waveform = np.sin(2 * np.pi * motion["frequency_hz"] * times)[:, None] * axis
    trajectory = np.zeros((12, 20, 3))
    trajectory[:8] = waveform * motion["amplitude_3d_m"] * scale
    masks = {"housing": np.arange(12) < 8, "static": np.arange(12) >= 8}

    result = compute_recovery(trajectory, times, masks, motion, scale)

    assert result["recovery_pass"]
    assert np.isclose(result["amplitude_ratio"], 1.0)
    assert np.isclose(result["absolute_phase_error_deg"], 0.0, atol=1e-8)
    assert np.isclose(result["direction_cosine"], 1.0)
    assert np.isclose(result["waveform_nrmse"], 0.0, atol=1e-12)
    assert np.isclose(result["static_leakage_ratio"], 0.0, atol=1e-12)


def test_amplitude_collapse_fails():
    motion = _motion()
    scale = 8.29425932005073
    times = np.arange(20) / 20.003929910241613
    axis = np.asarray(motion["axis"])
    waveform = np.sin(2 * np.pi * motion["frequency_hz"] * times)[:, None] * axis
    trajectory = np.zeros((4, 20, 3))
    trajectory[:2] = waveform * motion["amplitude_3d_m"] * scale * 0.02
    masks = {"housing": np.arange(4) < 2, "static": np.arange(4) >= 2}

    result = compute_recovery(trajectory, times, masks, motion, scale)

    assert not result["recovery_pass"]
    assert np.isclose(result["amplitude_ratio"], 0.02)
    assert result["direction_cosine"] > 0.99


def test_region_image_metrics_separate_housing_and_background():
    target = np.zeros((2, 2, 3))
    render = np.ones((2, 2, 3)) * 0.1
    mask = np.asarray([[True, False], [False, False]])

    result = region_image_metrics(render, target, mask)

    assert np.isclose(result["housing_l1"], 0.1)
    assert np.isclose(result["background_l1"], 0.1)
    assert np.isclose(result["full_l1"], 0.1)
    assert np.isclose(result["full_psnr"], 20.0)
