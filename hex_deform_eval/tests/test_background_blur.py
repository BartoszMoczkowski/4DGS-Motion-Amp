import cv2
import numpy as np

from hex_deform_eval.background_blur import (
    build_clamped_window_indices,
    composite_background_blur,
    composite_with_background,
    high_frequency_energy,
    temporal_median_blurred,
)
from hex_deform_eval.roi_background import make_blend_mask


def test_blur_preserves_solid_foreground_and_feathers_transition():
    rng = np.random.default_rng(8)
    raw = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
    roi = np.zeros((96, 128), dtype=np.uint8)
    roi[24:72, 40:88] = 1
    blend = make_blend_mask(roi, feather_px=8)

    processed = composite_background_blur(raw, blend, sigma=4)

    assert np.array_equal(processed[roi == 1], raw[roi == 1])
    assert np.array_equal(processed[blend >= 1], raw[blend >= 1])
    assert np.any(processed[blend == 0] != raw[blend == 0])
    assert processed.dtype == np.uint8


def test_background_blur_reduces_saved_image_high_frequency_energy(tmp_path):
    rng = np.random.default_rng(11)
    raw = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    roi = np.zeros((128, 128), dtype=np.uint8)
    roi[40:88, 40:88] = 1
    blend = make_blend_mask(roi, feather_px=4)
    background = blend == 0
    processed = composite_background_blur(raw, blend, sigma=8)
    path = tmp_path / "processed.png"
    assert cv2.imwrite(str(path), processed)
    stored = cv2.imread(str(path), cv2.IMREAD_COLOR)

    assert high_frequency_energy(stored, background) < 0.02 * high_frequency_energy(raw, background)
    assert np.array_equal(stored[roi == 1], raw[roi == 1])


def test_build_clamped_window_indices_edges():
    assert build_clamped_window_indices(0, 10, 5) == [0, 0, 0, 1, 2]
    assert build_clamped_window_indices(4, 10, 5) == [2, 3, 4, 5, 6]
    assert build_clamped_window_indices(9, 10, 5) == [7, 8, 9, 9, 9]


def test_temporal_median_eliminates_bg_impulse_and_preserves_fg():
    rng = np.random.default_rng(17)
    base = rng.integers(30, 200, (64, 64, 3), dtype=np.uint8)
    roi = np.zeros((64, 64), dtype=np.uint8)
    roi[16:48, 16:48] = 1
    blend = make_blend_mask(roi, feather_px=4)

    # 5 blurred background frames where index 2 has a transient impulse spike outside ROI
    blurred_frames = [cv2.GaussianBlur(base, (0, 0), 4.0) for _ in range(5)]
    spiked = blurred_frames[2].copy()
    spiked[0:10, 0:10] = 255
    blurred_frames[2] = spiked

    med_bg = temporal_median_blurred(blurred_frames)
    raw_center = base.copy()
    raw_center[0:10, 0:10] = 255
    out = composite_with_background(raw_center, med_bg, blend)

    assert np.array_equal(out[blend >= 1], raw_center[blend >= 1])
    assert int(np.max(np.abs(out[0:10, 0:10].astype(np.int16) - blurred_frames[0][0:10, 0:10].astype(np.int16)))) == 0


def test_temporal_median_5frame_matches_numpy_exact():
    rng = np.random.default_rng(42)
    frames = [rng.integers(0, 256, (37, 53, 3), dtype=np.uint8) for _ in range(5)]
    expected = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    actual = temporal_median_blurred(frames)
    assert np.array_equal(actual, expected)
