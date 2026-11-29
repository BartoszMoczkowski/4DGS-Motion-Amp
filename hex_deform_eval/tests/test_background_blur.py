import cv2
import numpy as np

from hex_deform_eval.background_blur import composite_background_blur, high_frequency_energy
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
