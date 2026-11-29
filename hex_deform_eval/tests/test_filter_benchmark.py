import numpy as np

from hex_deform_eval.filter_benchmark import complex_gain_metrics, directional_motion_metrics
from hex_deform_eval.image_filters import FILTER_NAMES, apply_image_filter


def test_image_filters_preserve_shape_and_are_deterministic():
    image = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)

    for name in FILTER_NAMES:
        first = apply_image_filter(image, name)
        second = apply_image_filter(image, name)

        assert first.shape == image.shape
        assert first.dtype == np.uint8
        assert np.array_equal(first, second)


def test_directional_motion_metrics_recovers_known_projected_motion():
    times = np.arange(164) / 20.003929910241613 + 0.005
    direction = np.array([0.6, -0.8])
    amplitude = 0.4
    signal = amplitude * np.sin(2 * np.pi * 5.690745121784875 * times)
    tracks = (signal[:, None] * direction[None, :])[:, None, :]
    static = np.zeros_like(tracks)

    result = directional_motion_metrics(tracks, static, times, direction, amplitude)

    assert np.isclose(result["amplitude_ratio"], 1.0, atol=1e-6)
    assert np.isclose(result["absolute_phase_error_deg"], 0.0, atol=0.01)
    assert result["median_r2"] > 0.999
    assert result["recovery_pass"]


def test_complex_gain_uses_each_tracks_exact_reference_direction():
    times = np.arange(164) / 20.003929910241613 + 0.005
    directions = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, -0.8]])
    amplitudes = np.array([0.1, 0.3, 0.7])
    signal = np.sin(2 * np.pi * 5.690745121784875 * times)
    reference = signal[:, None, None] * directions[None, :, :] * amplitudes[None, :, None]
    static = np.zeros_like(reference)

    result = complex_gain_metrics(reference, reference, static, times)

    assert np.isclose(result["amplitude_ratio"], 1.0, atol=1e-8)
    assert result["absolute_phase_error_deg"] < 1e-6
    assert result["recovery_pass"]
