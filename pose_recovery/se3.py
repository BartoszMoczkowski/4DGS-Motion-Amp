"""Differentiable SE(3) rigid-body transformations for 3D Gaussians.

Conventions:
- Quaternions are scalar-first ``(w, x, y, z)``, matching 3DGS /
  ``diff_gaussian_rasterization`` and ``core/utils/general_utils.py:build_rotation``.
- Rotations are parameterized in the Lie algebra ``so(3)`` as axis-angle vectors
  ``omega`` (radians) and pivoted around the canonical object centroid ``pivot``
  so that rotation and translation gradients are decoupled.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def skew(v: torch.Tensor) -> torch.Tensor:
    """Return 3x3 skew-symmetric matrix ``[v]_x`` for a 3-vector ``v``."""
    vx, vy, vz = v[0], v[1], v[2]
    zero = torch.zeros_like(vx)
    return torch.stack(
        [
            torch.stack([zero, -vz, vy]),
            torch.stack([vz, zero, -vx]),
            torch.stack([-vy, vx, zero]),
        ],
        dim=0,
    )


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Differentiable Rodrigues map ``so(3) -> SO(3)`` (3x3 rotation matrix).

    Numerically stable near ``||omega|| -> 0`` using Taylor expansion so
    gradients through ``omega = 0`` are exact and finite.
    """
    theta_sq = torch.dot(omega, omega)
    K = skew(omega)
    K2 = K @ K
    I = torch.eye(3, dtype=omega.dtype, device=omega.device)

    # Use Taylor series when theta^2 < 1e-8 to avoid 0/0 in backward pass
    small = theta_sq < 1e-8
    theta_safe = torch.sqrt(torch.where(small, torch.ones_like(theta_sq), theta_sq))
    theta_sq_safe = torch.where(small, torch.ones_like(theta_sq), theta_sq)

    A_exact = torch.sin(theta_safe) / theta_safe
    B_exact = (1.0 - torch.cos(theta_safe)) / theta_sq_safe

    A_taylor = 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0
    B_taylor = 0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0

    A = torch.where(small, A_taylor, A_exact)
    B = torch.where(small, B_taylor, B_exact)
    return I + A * K + B * K2


def so3_exp_quat_wxyz(omega: torch.Tensor) -> torch.Tensor:
    """Differentiable map ``omega -> unit quaternion (w, x, y, z)``."""
    theta_sq = torch.dot(omega, omega)
    small = theta_sq < 1e-8
    theta_safe = torch.sqrt(torch.where(small, torch.ones_like(theta_sq), theta_sq))
    half_theta = 0.5 * theta_safe

    w_exact = torch.cos(half_theta)
    s_exact = torch.sin(half_theta) / theta_safe

    w_taylor = 1.0 - theta_sq / 8.0 + (theta_sq * theta_sq) / 384.0
    s_taylor = 0.5 - theta_sq / 48.0 + (theta_sq * theta_sq) / 3840.0

    w = torch.where(small, w_taylor, w_exact)
    s = torch.where(small, s_taylor, s_exact)
    xyz = s * omega
    q = torch.cat([w.unsqueeze(0), xyz], dim=0)
    return F.normalize(q, dim=0)


def quat_to_rotmat_wxyz(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion(s) ``(..., 4)`` in ``(w, x, y, z)`` order to ``(..., 3, 3)``."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(dim=-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def rotmat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """Convert a 3x3 rotation matrix to a unit quaternion ``(w, x, y, z)`` (non-batched)."""
    R_np = R.detach().cpu().double().numpy()
    trace = R_np[0, 0] + R_np[1, 1] + R_np[2, 2]
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R_np[2, 1] - R_np[1, 2]) * s
        y = (R_np[0, 2] - R_np[2, 0]) * s
        z = (R_np[1, 0] - R_np[0, 1]) * s
    elif R_np[0, 0] > R_np[1, 1] and R_np[0, 0] > R_np[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R_np[0, 0] - R_np[1, 1] - R_np[2, 2])
        w = (R_np[2, 1] - R_np[1, 2]) / s
        x = 0.25 * s
        y = (R_np[0, 1] + R_np[1, 0]) / s
        z = (R_np[0, 2] + R_np[2, 0]) / s
    elif R_np[1, 1] > R_np[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R_np[1, 1] - R_np[0, 0] - R_np[2, 2])
        w = (R_np[0, 2] - R_np[2, 0]) / s
        x = (R_np[0, 1] + R_np[1, 0]) / s
        y = 0.25 * s
        z = (R_np[1, 2] + R_np[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R_np[2, 2] - R_np[0, 0] - R_np[1, 1])
        w = (R_np[1, 0] - R_np[0, 1]) / s
        x = (R_np[0, 2] + R_np[2, 0]) / s
        y = (R_np[1, 2] + R_np[2, 1]) / s
        z = 0.25 * s
    q = torch.tensor([w, x, y, z], dtype=R.dtype, device=R.device)
    if q[0] < 0:
        q = -q
    return F.normalize(q, dim=0)


def quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product ``q1 * q2`` in ``(w, x, y, z)`` order with broadcasting.

    Satisfies ``R(q1 * q2) = R(q1) @ R(q2)``.
    """
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return torch.stack([w, x, y, z], dim=-1)


class PoseSE3(nn.Module):
    """Trainable 6-DoF rigid pose pivoted around a canonical centroid ``pivot``.

    Maps canonical points ``x`` to world points ``x' = R @ (x - pivot) + pivot + t``.
    """

    def __init__(
        self,
        pivot: torch.Tensor | None = None,
        init_omega: torch.Tensor | None = None,
        init_t: torch.Tensor | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        piv = torch.zeros(3, dtype=torch.float32, device=dev) if pivot is None else pivot.detach().to(dev, dtype=torch.float32)
        self.register_buffer("pivot", piv)
        om = torch.zeros(3, dtype=torch.float32, device=dev) if init_omega is None else init_omega.detach().clone().to(dev, dtype=torch.float32)
        tr = torch.zeros(3, dtype=torch.float32, device=dev) if init_t is None else init_t.detach().clone().to(dev, dtype=torch.float32)
        self.omega = nn.Parameter(om)
        self.t = nn.Parameter(tr)

    def R(self) -> torch.Tensor:
        return so3_exp(self.omega)

    def q_wxyz(self) -> torch.Tensor:
        return so3_exp_quat_wxyz(self.omega)

    def world_translation(self) -> torch.Tensor:
        """Equivalent world-origin translation ``t_world`` so ``x' = R @ x + t_world``."""
        R = self.R()
        return self.t + self.pivot - (R @ self.pivot)

    def transform_points(self, xyz: torch.Tensor) -> torch.Tensor:
        """Transform ``(N, 3)`` canonical points into world frame."""
        R = self.R()
        centered = xyz - self.pivot.unsqueeze(0)
        return centered @ R.transpose(0, 1) + (self.pivot + self.t).unsqueeze(0)

    def transform_rotations(self, q_canon_wxyz: torch.Tensor) -> torch.Tensor:
        """Left-multiply ``(N, 4)`` canonical unit quaternions by ``q_R``."""
        q_r = self.q_wxyz().unsqueeze(0)
        return F.normalize(quat_mul_wxyz(q_r, q_canon_wxyz), dim=-1)

    def matrix_4x4(self) -> torch.Tensor:
        T = torch.eye(4, dtype=self.omega.dtype, device=self.omega.device)
        T[:3, :3] = self.R()
        T[:3, 3] = self.world_translation()
        return T

    def clone_detached(self) -> "PoseSE3":
        return PoseSE3(
            pivot=self.pivot.detach().clone(),
            init_omega=self.omega.detach().clone(),
            init_t=self.t.detach().clone(),
            device=self.omega.device,
        )

    def summary_dict(self) -> dict:
        om_deg = (self.omega.detach().cpu() * (180.0 / math.pi)).tolist()
        t_val = self.t.detach().cpu().tolist()
        angle_deg = float(torch.linalg.norm(self.omega.detach()).item() * (180.0 / math.pi))
        trans_norm = float(torch.linalg.norm(self.t.detach()).item())
        return {
            "t": [round(v, 6) for v in t_val],
            "t_norm": round(trans_norm, 6),
            "omega_deg": [round(v, 4) for v in om_deg],
            "angle_deg": round(angle_deg, 4),
        }


def pose_error(
    R_hat: torch.Tensor,
    t_hat: torch.Tensor,
    R_gt: torch.Tensor,
    t_gt: torch.Tensor,
) -> Tuple[float, float]:
    """Compute Euclidean translation error ``e_t`` and geodesic rotation error ``e_R`` (deg)."""
    e_t = float(torch.linalg.norm(t_hat.detach().double() - t_gt.detach().double()).item())
    R_rel = R_gt.detach().double().transpose(0, 1) @ R_hat.detach().double()
    cos_theta = 0.5 * (torch.trace(R_rel).item() - 1.0)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    e_R_deg = math.degrees(math.acos(cos_theta))
    return e_t, e_R_deg
