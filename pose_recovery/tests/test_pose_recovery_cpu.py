"""Pure-CPU unit tests for standalone pose_recovery math, losses, and COLMAP loader."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from pose_recovery.cameras import load_colmap_cameras
from pose_recovery.gaussian_object import eval_sh
from pose_recovery.losses import precompute_distance_transform, silhouette_distance_loss
from pose_recovery.se3 import (
    PoseSE3,
    pose_error,
    quat_mul_wxyz,
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
    so3_exp,
    so3_exp_quat_wxyz,
)


def test_so3_exp_orthogonality_and_small_angle_grad() -> None:
    for vec in ([0.0, 0.0, 0.0], [1e-6, -2e-6, 1e-6], [0.3, -0.7, 1.1]):
        omega = torch.tensor(vec, dtype=torch.float32, requires_grad=True)
        R = so3_exp(omega)
        assert torch.allclose(R @ R.T, torch.eye(3), atol=1e-5)
        assert abs(torch.linalg.det(R).item() - 1.0) < 1e-5
        loss = (R * torch.arange(9, dtype=torch.float32).view(3, 3)).sum()
        loss.backward()
        assert torch.isfinite(omega.grad).all()


def test_quaternion_composition_matches_matrix_multiplication() -> None:
    omega = torch.tensor([0.4, -0.6, 0.9], dtype=torch.float32)
    R_pose = so3_exp(omega)
    q_pose = so3_exp_quat_wxyz(omega)
    assert torch.allclose(quat_to_rotmat_wxyz(q_pose), R_pose, atol=1e-5)
    assert torch.allclose(rotmat_to_quat_wxyz(R_pose).abs(), q_pose.abs(), atol=1e-5)

    torch.manual_seed(0)
    q_gauss = torch.nn.functional.normalize(torch.randn(16, 4), dim=-1)
    R_gauss = quat_to_rotmat_wxyz(q_gauss)
    q_composed = quat_mul_wxyz(q_pose.unsqueeze(0), q_gauss)
    R_composed = quat_to_rotmat_wxyz(q_composed)
    R_expected = R_pose.unsqueeze(0) @ R_gauss
    assert torch.allclose(R_composed, R_expected, atol=1e-5)


def test_pose_se3_pivot_and_error() -> None:
    pivot = torch.tensor([1.0, 2.0, 3.0])
    omega = torch.tensor([0.0, 0.0, math.radians(30.0)])
    t = torch.tensor([0.2, -0.1, 0.05])
    pose = PoseSE3(pivot=pivot, init_omega=omega, init_t=t)

    # Pivot itself moves purely by t (independent of rotation!)
    out_pivot = pose.transform_points(pivot.unsqueeze(0)).squeeze(0)
    assert torch.allclose(out_pivot, pivot + t, atol=1e-5)

    # Compare against identity
    ident = PoseSE3(pivot=pivot)
    e_t, e_R_deg = pose_error(pose.R(), pose.t, ident.R(), ident.t)
    assert abs(e_t - float(torch.linalg.norm(t).item())) < 1e-5
    assert abs(e_R_deg - 30.0) < 1e-3


def test_sh_eval_finite_and_differentiable() -> None:
    torch.manual_seed(1)
    sh = torch.randn(8, 3, 16)
    dirs = torch.nn.functional.normalize(torch.randn(8, 3), dim=-1).requires_grad_(True)
    rgb = eval_sh(3, sh, dirs)
    assert rgb.shape == (8, 3)
    rgb.sum().backward()
    assert torch.isfinite(dirs.grad).all()


def test_distance_transform_loss_gradient_with_zero_overlap() -> None:
    # Target box on the right (x in [45, 55]), predicted box on the left (x in [5, 15]) -> zero overlap
    H, W = 64, 64
    gt_mask = torch.zeros((1, H, W), dtype=torch.float32)
    gt_mask[0, 26:38, 45:55] = 1.0
    dt_out = precompute_distance_transform(gt_mask)

    # Differentiable shifted soft Gaussian blob parameterized by center (cx, cy)
    cx = torch.tensor(10.0, requires_grad=True)
    cy = torch.tensor(32.0, requires_grad=True)
    ys = torch.arange(H, dtype=torch.float32).view(1, H, 1)
    xs = torch.arange(W, dtype=torch.float32).view(1, 1, W)
    pred_mask = torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * 3.0 ** 2))

    loss = silhouette_distance_loss(pred_mask, gt_mask, dt_out, w_overlap=1.0, w_dt=4.0, w_centroid=0.0)
    loss.backward()
    # Decreasing loss requires moving cx right (+x), so dL/dcx must be strictly negative!
    assert cx.grad is not None and cx.grad.item() < -1e-4


def test_colmap_loader_on_8_12_scene() -> None:
    scene_dir = Path("data/multipleview/8_12_turbine_vibration_undistorted")
    if not (scene_dir / "sparse_" / "cameras.bin").is_file():
        pytest.skip("8_12_turbine_vibration_undistorted not present")
    cams = load_colmap_cameras(scene_dir)
    assert len(cams) == 10
    assert [c.cam_name for c in cams] == [f"cam{i:02d}" for i in range(1, 11)]
    assert cams[0].width == 3200 and cams[0].height == 1800
