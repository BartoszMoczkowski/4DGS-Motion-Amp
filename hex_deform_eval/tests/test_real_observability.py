import numpy as np

from hex_deform_eval.real_observability import (
    analyze_track,
    camera_times,
    harmonic_fit,
    moving_pass,
    roi_mask,
    static_pass,
    track_template,
)


def test_harmonic_fit_recovers_nonuniform_timestamp_signal():
    times = np.linspace(0.0, 4.0, 200) ** 1.01
    frequency = 5.690745121784875
    signal = 0.2 * np.sin(2 * np.pi * frequency * times + 0.3)

    amplitude, r2, _ = harmonic_fit(signal, times, frequency)

    assert np.isclose(amplitude, 0.2)
    assert np.isclose(r2, 1.0)


def test_static_and_moving_gates_have_distinct_roles():
    times = np.arange(261) / 20.0
    frequency = 5.690745121784875
    static_uv = np.zeros((len(times), 2))
    moving_uv = np.zeros((len(times), 2))
    moving_uv[:, 0] = 0.2 * np.sin(2 * np.pi * frequency * times)
    static_metrics = analyze_track(static_uv, times, frequency)
    moving_metrics = analyze_track(moving_uv, times, frequency)

    assert static_pass(static_metrics, stable=True)
    assert not moving_pass(static_metrics, stable=True)
    assert moving_pass(moving_metrics, stable=True)
    assert not static_pass(moving_metrics, stable=True)


def test_common_mode_subtraction_preserves_relative_housing_motion():
    times = np.arange(261) / 20.0
    frequency = 5.690745121784875
    common = 0.1 * np.sin(2 * np.pi * frequency * times)
    housing = np.stack([common + 0.2 * np.sin(2 * np.pi * frequency * times + 0.4), np.zeros(len(times))], axis=1)
    static = np.stack([common, np.zeros(len(times))], axis=1)
    corrected = housing - static

    raw = analyze_track(housing, times, frequency)
    relative = analyze_track(corrected, times, frequency)

    assert moving_pass(raw, stable=True)
    assert moving_pass(relative, stable=True)
    assert np.isclose(relative["amplitude_px"], 0.2, atol=2e-5)


def test_roi_exclusion_removes_unwanted_surface():
    mask = roi_mask((100, 200), [[0.25, 0.25, 0.75, 0.75]], [[0.4, 0.4, 0.6, 0.6]])

    assert mask[50, 60] == 255
    assert mask[50, 100] == 0
    assert mask[10, 100] == 0


def test_incomplete_track_is_rejected_without_nan_metrics():
    times = np.arange(20) / 20.0
    uv = np.zeros((20, 2))
    uv[3:] = np.nan

    metrics = analyze_track(uv, times, 5.690745121784875, scan=True)

    assert not metrics["bounded"]
    assert not moving_pass(metrics, stable=False)
    assert np.isfinite(metrics["r2"])


def test_track_template_recovers_subpixel_vertical_shift():
    rng = np.random.default_rng(7)
    base = rng.uniform(40, 210, size=(81, 81)).astype(np.float32)
    import cv2

    base = cv2.GaussianBlur(base, (5, 5), 1.0)
    frames = [np.clip(np.rint(base), 0, 255).astype(np.uint8)]
    for dy in (0.35, -0.35):
        m = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, dy]])
        shifted = cv2.warpAffine(base, m, (81, 81), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        frames.append(np.clip(np.rint(shifted), 0, 255).astype(np.uint8))

    pts = np.array([[40.0, 40.0]], dtype=np.float32)
    tracks, corr = track_template(frames, pts, patch_radius=12, search_radius=6)

    assert abs((tracks[1, 0, 1] - 40.0) - 0.35) < 0.05
    assert abs((tracks[2, 0, 1] - 40.0) - (-0.35)) < 0.05
    assert np.all(corr > 0.95)


def test_camera_times_prefers_frame_times_s_with_gap():
    offsets = {
        "fps": 20.0,
        "exposure_s": 0.01,
        "offsets_s": {"cam01": 0.0},
        "frame_times_s": {"cam01": [0.0, 0.05, 0.15, 0.20]},
    }
    t = camera_times(offsets, "cam01", 4)
    assert np.allclose(t, [0.005, 0.055, 0.155, 0.205])

