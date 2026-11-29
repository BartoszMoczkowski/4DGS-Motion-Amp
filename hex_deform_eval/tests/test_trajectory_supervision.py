import importlib.util

import numpy as np
import torch

from hex_deform_eval.trajectory_supervision import (
    active_loss_weights,
    displacement_loss,
    reprojection_loss,
    triangulated_displacement_loss,
)


def test_displacement_loss_targets_motion_not_canonical_position():
    motion = {"axis": [1.0, 0.0, 0.0], "amplitude_3d_m": 1.0, "frequency_hz": 1.0}
    canonical = torch.tensor([[2.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    housing = torch.tensor([True, False])
    exact = canonical + torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    exact_loss, _, _ = displacement_loss(exact, canonical, housing, 0.25, motion, 1.0)
    collapsed, housing_loss, static_loss = displacement_loss(canonical, canonical, housing, 0.25, motion, 1.0)

    assert torch.isclose(exact_loss, torch.tensor(0.0), atol=1e-7)
    assert torch.isclose(housing_loss, torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(static_loss, torch.tensor(0.0), atol=1e-7)
    assert torch.isclose(collapsed, torch.tensor(1.0), atol=1e-6)


def test_reprojection_loss_matches_gt_projected_displacement():
    spec = importlib.util.spec_from_file_location("graphics_utils", "core/utils/graphics_utils.py")
    graphics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(graphics)
    focal = 1000.0
    width, height = 2000, 1000
    fovx = 2 * np.arctan(width / (2 * focal))
    fovy = 2 * np.arctan(height / (2 * focal))
    rotation = np.eye(3)
    translation = np.zeros(3)
    world_view = torch.tensor(graphics.getWorld2View2(rotation, translation)).T
    projection = graphics.getProjectionMatrix(0.01, 100.0, fovx, fovy).T
    camera = type("Camera", (), {
        "full_proj_transform": world_view @ projection,
        "image_width": width,
        "image_height": height,
    })()
    motion = {"axis": [1.0, 0.0, 0.0], "amplitude_3d_m": 1.0, "frequency_hz": 1.0}
    canonical = torch.tensor([[1.0, 0.0, 5.0], [0.0, 0.0, 5.0]])
    housing = torch.tensor([True, False])
    exact = canonical + torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    exact_loss, _, _ = reprojection_loss(exact, canonical, housing, 0.25, motion, 1.0, camera)
    collapsed, _, _ = reprojection_loss(canonical, canonical, housing, 0.25, motion, 1.0, camera)

    assert torch.isclose(exact_loss, torch.tensor(0.0), atol=1e-6)
    assert collapsed > 0


def test_triangulated_displacement_loss_uses_displacement_not_absolute_anchor():
    canonical = torch.tensor([[2.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    housing = torch.tensor([True, False])
    displacement = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    exact, _, _ = triangulated_displacement_loss(canonical + displacement, canonical, housing, displacement, 1.0)
    collapsed, _, _ = triangulated_displacement_loss(canonical, canonical, housing, displacement, 1.0)

    assert torch.isclose(exact, torch.tensor(0.0), atol=1e-7)
    assert torch.isclose(collapsed, torch.tensor(1.0), atol=1e-6)


def test_c4_reports_active_loss_weights():
    assert active_loss_weights("C4", 0.01, 0.05) == (0.01, 0.05)
    assert active_loss_weights("C3", 0.01, 0.05) == (0.01, 0.0)
    assert active_loss_weights("C2", 0.01, 0.05) == (0.0, 0.05)
