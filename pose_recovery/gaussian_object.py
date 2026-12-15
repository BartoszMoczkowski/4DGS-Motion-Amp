"""Standalone frozen 3D Gaussian object and static background loaders.

Zero imports from ``core/`` or ``orchestrator/``. Reads standard 3DGS ``.ply``
files directly with ``plyfile`` and stores all canonical Gaussian attributes as
frozen tensors (no ``requires_grad``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData

# Standard Spherical Harmonics constants (degrees 0..3)
C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
]
C3 = [
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
]


def eval_sh(deg: int, sh: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """Evaluate spherical harmonics at unit directions ``dirs`` (N, 3).

    ``sh`` has shape ``(N, 3, (deg+1)^2)``. Returns linear SH values ``(N, 3)``
    (add ``0.5`` and clamp at ``0.0`` to convert to RGB, matching 3DGS).
    """
    result = C0 * sh[..., 0]
    if deg > 0:
        x, y, z = dirs[..., 0:1], dirs[..., 1:2], dirs[..., 2:3]
        result = result - C1 * y * sh[..., 1] + C1 * z * sh[..., 2] - C1 * x * sh[..., 3]
        if deg > 1:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            result = (
                result
                + C2[0] * xy * sh[..., 4]
                + C2[1] * yz * sh[..., 5]
                + C2[2] * (2.0 * zz - xx - yy) * sh[..., 6]
                + C2[3] * xz * sh[..., 7]
                + C2[4] * (xx - yy) * sh[..., 8]
            )
            if deg > 2:
                result = (
                    result
                    + C3[0] * y * (3.0 * xx - yy) * sh[..., 9]
                    + C3[1] * xy * z * sh[..., 10]
                    + C3[2] * y * (4.0 * zz - xx - yy) * sh[..., 11]
                    + C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh[..., 12]
                    + C3[4] * x * (4.0 * zz - xx - yy) * sh[..., 13]
                    + C3[5] * z * (xx - yy) * sh[..., 14]
                    + C3[6] * x * (xx - 3.0 * yy) * sh[..., 15]
                )
    return result


def load_ply_gaussians(ply_path: str | Path) -> Dict[str, np.ndarray]:
    """Read standard 3DGS PLY vertex properties into raw float32 numpy arrays."""
    plydata = PlyData.read(str(ply_path))
    verts = plydata.elements[0]

    xyz = np.stack(
        (np.asarray(verts["x"]), np.asarray(verts["y"]), np.asarray(verts["z"])),
        axis=1,
    ).astype(np.float32)
    opacities = np.asarray(verts["opacity"], dtype=np.float32)[..., np.newaxis]

    f_dc = np.zeros((xyz.shape[0], 3, 1), dtype=np.float32)
    f_dc[:, 0, 0] = np.asarray(verts["f_dc_0"], dtype=np.float32)
    f_dc[:, 1, 0] = np.asarray(verts["f_dc_1"], dtype=np.float32)
    f_dc[:, 2, 0] = np.asarray(verts["f_dc_2"], dtype=np.float32)

    extra_names = sorted(
        [p.name for p in verts.properties if p.name.startswith("f_rest_")],
        key=lambda n: int(n.split("_")[-1]),
    )
    if extra_names:
        total_sh = (len(extra_names) + 3) // 3
        sh_degree = int(round(math.sqrt(total_sh))) - 1
        f_rest = np.zeros((xyz.shape[0], len(extra_names)), dtype=np.float32)
        for i, name in enumerate(extra_names):
            f_rest[:, i] = np.asarray(verts[name], dtype=np.float32)
        f_rest = f_rest.reshape((xyz.shape[0], 3, (sh_degree + 1) ** 2 - 1))
    else:
        sh_degree = 0
        f_rest = np.zeros((xyz.shape[0], 3, 0), dtype=np.float32)

    scale_names = sorted(
        [p.name for p in verts.properties if p.name.startswith("scale_")],
        key=lambda n: int(n.split("_")[-1]),
    )
    scales = np.stack([np.asarray(verts[n], dtype=np.float32) for n in scale_names], axis=1)

    rot_names = sorted(
        [p.name for p in verts.properties if p.name.startswith("rot_")],
        key=lambda n: int(n.split("_")[-1]),
    )
    rots = np.stack([np.asarray(verts[n], dtype=np.float32) for n in rot_names], axis=1)

    return {
        "xyz": xyz,
        "opacity_raw": opacities,
        "f_dc": f_dc,          # (N, 3, 1)
        "f_rest": f_rest,      # (N, 3, K-1)
        "scales_raw": scales,  # (N, 3)
        "rots_raw": rots,      # (N, 4) in (w, x, y, z)
        "sh_degree": np.array(sh_degree, dtype=np.int32),
    }


class FrozenGaussianObject:
    """Frozen canonical foreground 3D Gaussian object.

    Stores activated, non-trainable tensors on the target device:
    - ``xyz``: ``(N, 3)``
    - ``scales``: ``(N, 3)`` (after ``exp``)
    - ``rotations``: ``(N, 4)`` unit quaternions in ``(w, x, y, z)`` order
    - ``opacities``: ``(N, 1)`` (after ``sigmoid``)
    - ``shs_dc`` / ``shs_rest`` / ``shs``: ``(N, K, 3)`` (rasterizer layout) and
      ``shs_eval``: ``(N, 3, K)`` (``eval_sh`` layout)
    """

    def __init__(
        self,
        xyz: torch.Tensor,
        scales: torch.Tensor,
        rotations: torch.Tensor,
        opacities: torch.Tensor,
        f_dc: torch.Tensor,
        f_rest: torch.Tensor,
        sh_degree: int,
        device: str | torch.device = "cpu",
    ) -> None:
        dev = torch.device(device)
        self.device = dev
        self.sh_degree = int(sh_degree)
        self.xyz = xyz.detach().to(dev, dtype=torch.float32)
        self.scales = scales.detach().to(dev, dtype=torch.float32)
        self.rotations = F.normalize(rotations.detach().to(dev, dtype=torch.float32), dim=-1)
        self.opacities = opacities.detach().to(dev, dtype=torch.float32)

        # f_dc: (N, 3, 1), f_rest: (N, 3, K-1)
        self.shs_eval = torch.cat([f_dc, f_rest], dim=2).detach().to(dev, dtype=torch.float32)
        # Rasterizer expects (N, K, 3)
        self.shs = self.shs_eval.transpose(1, 2).contiguous()

        # Robust centroid and bounding-box diagonal D from non-transparent Gaussians
        opaque_mask = (self.opacities.squeeze(-1) > 0.1)
        pts = self.xyz[opaque_mask] if opaque_mask.any() else self.xyz
        weights = self.opacities.squeeze(-1)[opaque_mask] if opaque_mask.any() else torch.ones(pts.shape[0], device=dev)
        self.centroid = (pts * weights.unsqueeze(-1)).sum(dim=0) / (weights.sum() + 1e-8)

        if pts.shape[0] >= 16:
            q_lo = torch.quantile(pts, 0.01, dim=0)
            q_hi = torch.quantile(pts, 0.99, dim=0)
        else:
            q_lo = pts.min(dim=0).values
            q_hi = pts.max(dim=0).values
        self.bbox_min = q_lo
        self.bbox_max = q_hi
        self.bbox_diag = float(torch.linalg.norm(q_hi - q_lo).item())

    @property
    def num_points(self) -> int:
        return int(self.xyz.shape[0])

    @classmethod
    def from_ply(
        cls,
        ply_path: str | Path,
        device: str | torch.device = "cpu",
        min_opacity: float = 0.0,
        roi_bbox: Optional[Tuple[float, float, float, float, float, float]] = None,
    ) -> "FrozenGaussianObject":
        raw = load_ply_gaussians(ply_path)
        xyz = torch.from_numpy(raw["xyz"])
        scales = torch.exp(torch.from_numpy(raw["scales_raw"]))
        rots = F.normalize(torch.from_numpy(raw["rots_raw"]), dim=-1)
        opacities = torch.sigmoid(torch.from_numpy(raw["opacity_raw"]))
        f_dc = torch.from_numpy(raw["f_dc"])
        f_rest = torch.from_numpy(raw["f_rest"])
        sh_degree = int(raw["sh_degree"])

        keep = torch.ones(xyz.shape[0], dtype=torch.bool)
        if min_opacity > 0.0:
            keep &= opacities.squeeze(-1) >= min_opacity
        if roi_bbox is not None:
            x0, y0, z0, x1, y1, z1 = roi_bbox
            keep &= (
                (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1)
                & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1)
                & (xyz[:, 2] >= z0) & (xyz[:, 2] <= z1)
            )
        if not keep.all():
            xyz = xyz[keep]
            scales = scales[keep]
            rots = rots[keep]
            opacities = opacities[keep]
            f_dc = f_dc[keep]
            f_rest = f_rest[keep]

        return cls(
            xyz=xyz,
            scales=scales,
            rotations=rots,
            opacities=opacities,
            f_dc=f_dc,
            f_rest=f_rest,
            sh_degree=sh_degree,
            device=device,
        )

    def eval_rotated_colors(
        self,
        means3D_world: torch.Tensor,
        R: torch.Tensor,
        camera_center: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate view-dependent SH colors in the object's canonical frame.

        Transforming the viewing direction by ``R^T`` into canonical space is
        exact for all SH degrees (0..3) and fully differentiable w.r.t. ``R``
        and ``means3D_world``.
        """
        dir_world = means3D_world - camera_center.unsqueeze(0)
        dir_world = F.normalize(dir_world, dim=-1, eps=1e-8)
        # Row-vector form of R^T @ v is v @ R
        dir_canon = dir_world @ R
        rgb = eval_sh(self.sh_degree, self.shs_eval, dir_canon) + 0.5
        return torch.clamp_min(rgb, 0.0)


class FrozenBackground:
    """Frozen static background Gaussians with optional per-camera affine SH-DC adapter."""

    def __init__(
        self,
        bg_ply: str | Path,
        appearance_state_json: Optional[str | Path] = None,
        device: str | torch.device = "cpu",
    ) -> None:
        dev = torch.device(device)
        self.device = dev
        raw = load_ply_gaussians(bg_ply)
        self.xyz = torch.from_numpy(raw["xyz"]).to(dev, dtype=torch.float32)
        self.scales = torch.exp(torch.from_numpy(raw["scales_raw"])).to(dev, dtype=torch.float32)
        self.rotations = F.normalize(torch.from_numpy(raw["rots_raw"]).to(dev, dtype=torch.float32), dim=-1)
        self.opacities = torch.sigmoid(torch.from_numpy(raw["opacity_raw"])).to(dev, dtype=torch.float32)
        self.sh_degree = int(raw["sh_degree"])

        # Store f_dc (N, 1, 3) and f_rest (N, K-1, 3) for fast per-camera affine adjustment
        self.f_dc = torch.from_numpy(raw["f_dc"]).transpose(1, 2).contiguous().to(dev, dtype=torch.float32)
        self.f_rest = torch.from_numpy(raw["f_rest"]).transpose(1, 2).contiguous().to(dev, dtype=torch.float32)

        self.adapter_params: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        if appearance_state_json is not None and Path(appearance_state_json).is_file():
            state = json.loads(Path(appearance_state_json).read_text(encoding="utf-8"))
            for cam_name, p in state.get("params", {}).items():
                gain = torch.tensor(p["gain"], dtype=torch.float32, device=dev).view(1, 1, 3)
                bias = torch.tensor(p["bias"], dtype=torch.float32, device=dev).view(1, 1, 3)
                self.adapter_params[cam_name] = (gain, bias)

        self._color_cache: Dict[str, torch.Tensor] = {}

    @property
    def num_points(self) -> int:
        return int(self.xyz.shape[0])

    def get_precomp_colors(self, cam_name: str, camera_center: torch.Tensor) -> torch.Tensor:
        """Precompute static background RGB colors for a fixed camera (cached)."""
        if cam_name in self._color_cache:
            return self._color_cache[cam_name]

        f_dc = self.f_dc
        if cam_name in self.adapter_params:
            gain, bias = self.adapter_params[cam_name]
            f_dc = f_dc * gain + bias

        shs_eval = torch.cat([f_dc, self.f_rest], dim=1).transpose(1, 2).contiguous()
        dirs = F.normalize(self.xyz - camera_center.unsqueeze(0), dim=-1, eps=1e-8)
        rgb = torch.clamp_min(eval_sh(self.sh_degree, shs_eval, dirs) + 0.5, 0.0)
        self._color_cache[cam_name] = rgb.detach()
        return self._color_cache[cam_name]
