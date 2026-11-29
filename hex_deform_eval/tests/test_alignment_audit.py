import importlib.util

import numpy as np
import torch

from hex_deform_eval.alignment_audit import compare_phasors, fit_phasor, phasor_summary, project_production


def test_alignment_phasor_detects_five_millisecond_phase_shift():
    frequency = 5.690745121784875
    base = np.arange(20) / 20.003929910241613
    capture = base + 0.005
    axis = np.array([0.8, 0.6])
    observed_fit = fit_phasor(np.sin(2 * np.pi * frequency * capture)[:, None] * axis, capture, frequency)
    uncorrected_fit = fit_phasor(np.sin(2 * np.pi * frequency * base)[:, None] * axis, capture, frequency)
    corrected_fit = fit_phasor(np.sin(2 * np.pi * frequency * capture)[:, None] * axis, capture, frequency)
    observed = phasor_summary(observed_fit)

    uncorrected = compare_phasors(uncorrected_fit, observed)
    corrected = compare_phasors(corrected_fit, observed)

    assert np.isclose(uncorrected["phase_error_deg"], -np.degrees(2 * np.pi * frequency * 0.005), atol=1e-8)
    assert np.isclose(uncorrected["amplitude_ratio"], 1.0)
    assert np.isclose(uncorrected["direction_cosine"], 1.0)
    assert np.isclose(corrected["phase_error_deg"], 0.0, atol=1e-8)


def test_production_projection_matches_direct_opencv():
    spec = importlib.util.spec_from_file_location("graphics_utils", "core/utils/graphics_utils.py")
    graphics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(graphics)
    focal = 1846.104795723082
    width, height = 3200, 1800
    fovx = 2 * np.arctan(width / (2 * focal))
    fovy = 2 * np.arctan(height / (2 * focal))
    rotation = np.eye(3)
    translation = np.array([-1.0, 0.0, 0.0])
    world_view = torch.tensor(graphics.getWorld2View2(rotation, translation)).T
    projection = graphics.getProjectionMatrix(0.01, 100.0, fovx, fovy).T
    camera = type("Camera", (), {
        "full_proj_transform": world_view @ projection,
        "image_width": width,
        "image_height": height,
    })()

    projected = project_production(np.array([[2.0, 1.0, 5.0]]), camera)[0]

    assert np.allclose(projected, [focal / 5 + width / 2, focal / 5 + height / 2])
