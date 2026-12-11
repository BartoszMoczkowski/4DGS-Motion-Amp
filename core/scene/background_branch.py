"""Compositional static background branch, per-run appearance adapter, and alignment gate.

Implements the reusable static background architecture for repeated 4DGS experiments:
- ``StaticBackgroundBranch``: loads a versioned, immutable 3DGS background asset
  (``background.ply`` + ``manifest.json`` with SHA-256 verification) and registers its
  geometric parameters as non-trainable buffers so Adam, densification, pruning, and
  opacity reset can never mutate the shared background.
- ``AppearanceAdapter``: lightweight per-camera or global affine transform in SH-DC space
  (``f_dc' = f_dc * gain + bias``) with tight clamping and L2 regularization.
- ``compare_sparse_calibration`` & ``verify_and_fit_background_alignment``: pre-flight
  calibration drift check and static-region appearance warmup producing
  ``bg_alignment_report.json``.
- ``filter_pcd_to_roi`` / ``sample_roi_pcd``: foreground initialization strictly inside
  the padded target ROI volume.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from plyfile import PlyData
from torch import nn

try:
    from utils.graphics_utils import BasicPointCloud
except Exception:  # pragma: no cover - fallback for isolated CPU imports
    from typing import NamedTuple

    class BasicPointCloud(NamedTuple):  # type: ignore[no-redef]
        points: np.ndarray
        colors: np.ndarray
        normals: np.ndarray


BACKGROUND_REF_FILENAME = "background_ref.json"
APPEARANCE_WEIGHTS_FILENAME = "appearance_adapter.pth"
APPEARANCE_STATE_FILENAME = "appearance_adapter_state.json"
ALIGNMENT_REPORT_FILENAME = "bg_alignment_report.json"


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_ply_arrays(ply_path: str | Path, max_sh_degree: int = 3) -> dict[str, np.ndarray]:
    """Read standard 3DGS PLY vertex attributes into float32 numpy arrays."""
    plydata = PlyData.read(str(ply_path))
    verts = plydata.elements[0]

    xyz = np.stack(
        (np.asarray(verts["x"]), np.asarray(verts["y"]), np.asarray(verts["z"])),
        axis=1,
    ).astype(np.float32)
    opacities = np.asarray(verts["opacity"], dtype=np.float32)[..., np.newaxis]

    features_dc = np.zeros((xyz.shape[0], 3, 1), dtype=np.float32)
    features_dc[:, 0, 0] = np.asarray(verts["f_dc_0"], dtype=np.float32)
    features_dc[:, 1, 0] = np.asarray(verts["f_dc_1"], dtype=np.float32)
    features_dc[:, 2, 0] = np.asarray(verts["f_dc_2"], dtype=np.float32)

    extra_f_names = sorted(
        [p.name for p in verts.properties if p.name.startswith("f_rest_")],
        key=lambda x: int(x.split("_")[-1]),
    )
    expected_rest = 3 * (max_sh_degree + 1) ** 2 - 3
    if len(extra_f_names) != expected_rest:
        # Infer SH degree from PLY if caller passed a different default
        total_sh = (len(extra_f_names) + 3) // 3
        inferred_deg = int(round(math.sqrt(total_sh))) - 1
        if 3 * (inferred_deg + 1) ** 2 - 3 != len(extra_f_names):
            raise ValueError(
                f"Unexpected f_rest_ count {len(extra_f_names)} in {ply_path} "
                f"(expected {expected_rest} for sh_degree={max_sh_degree})"
            )
        max_sh_degree = inferred_deg

    features_extra = np.zeros((xyz.shape[0], len(extra_f_names)), dtype=np.float32)
    for idx, attr_name in enumerate(extra_f_names):
        features_extra[:, idx] = np.asarray(verts[attr_name], dtype=np.float32)
    features_extra = features_extra.reshape(
        (xyz.shape[0], 3, (max_sh_degree + 1) ** 2 - 1)
    )

    scale_names = sorted(
        [p.name for p in verts.properties if p.name.startswith("scale_")],
        key=lambda x: int(x.split("_")[-1]),
    )
    scales = np.zeros((xyz.shape[0], len(scale_names)), dtype=np.float32)
    for idx, attr_name in enumerate(scale_names):
        scales[:, idx] = np.asarray(verts[attr_name], dtype=np.float32)

    rot_names = sorted(
        [p.name for p in verts.properties if p.name.startswith("rot")],
        key=lambda x: int(x.split("_")[-1]),
    )
    rots = np.zeros((xyz.shape[0], len(rot_names)), dtype=np.float32)
    for idx, attr_name in enumerate(rot_names):
        rots[:, idx] = np.asarray(verts[attr_name], dtype=np.float32)

    return {
        "xyz": xyz,
        "features_dc": np.transpose(features_dc, (0, 2, 1)).copy(),  # [N, 1, 3]
        "features_rest": np.transpose(features_extra, (0, 2, 1)).copy(),  # [N, K, 3]
        "opacity": opacities,  # [N, 1]
        "scaling": scales,  # [N, 3]
        "rotation": rots,  # [N, 4]
        "sh_degree": np.array(max_sh_degree, dtype=np.int64),
    }


class StaticBackgroundBranch(nn.Module):
    """Immutable shared 3DGS static background branch (Arms C & D).

    In ``mode="compositional"`` (Arm D, default), all Gaussian parameters are registered
    as non-trainable buffers (``requires_grad=False``) and color adaptation is handled
    externally by :class:`AppearanceAdapter`.

    In ``mode="frozen_geom"`` (Arm C), geometric parameters ``{xyz, scaling, rotation,
    opacity}`` remain frozen buffers while SH color coefficients ``{features_dc,
    features_rest}`` are exposed as trainable ``nn.Parameter``s.
    """

    def __init__(
        self,
        asset_dir: str | Path,
        mode: str = "compositional",
        max_sh_degree: int = 3,
        device: str | torch.device = "cuda",
        verify_hash: bool = True,
    ) -> None:
        super().__init__()
        if mode not in ("compositional", "frozen_geom"):
            raise ValueError(
                f"StaticBackgroundBranch mode must be 'compositional' or 'frozen_geom', got {mode!r}"
            )

        self.asset_dir = Path(asset_dir)
        self.mode = mode
        self.manifest_path = self.asset_dir / "manifest.json"
        self.manifest: dict[str, Any] = {}
        if self.manifest_path.is_file():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

        ply_name = self.manifest.get("background_ply", "background.ply")
        self.ply_path = self.asset_dir / ply_name
        if not self.ply_path.is_file():
            # Allow passing a direct .ply path in unit tests / scripts
            if self.asset_dir.is_file() and self.asset_dir.suffix.lower() == ".ply":
                self.ply_path = self.asset_dir
                self.asset_dir = self.ply_path.parent
            else:
                raise FileNotFoundError(
                    f"Background PLY not found at {self.ply_path}"
                )

        self.ply_sha256 = sha256_file(self.ply_path)
        expected_sha = self.manifest.get("ply_sha256")
        if verify_hash and expected_sha and expected_sha != self.ply_sha256:
            raise ValueError(
                f"Background asset integrity check failed for {self.ply_path}: "
                f"expected sha256={expected_sha}, got {self.ply_sha256}"
            )

        self.bg_id: str = str(self.manifest.get("bg_id") or self.asset_dir.name)
        self.roi_bbox: Optional[tuple[float, ...]] = (
            tuple(float(v) for v in self.manifest["roi_bbox"])
            if self.manifest.get("roi_bbox") is not None
            else None
        )

        arrays = _load_ply_arrays(self.ply_path, max_sh_degree=max_sh_degree)
        self.max_sh_degree = int(arrays["sh_degree"])
        self.active_sh_degree = self.max_sh_degree

        dev = torch.device(device)
        xyz_t = torch.from_numpy(arrays["xyz"]).to(dev)
        scaling_t = torch.from_numpy(arrays["scaling"]).to(dev)
        rotation_t = torch.from_numpy(arrays["rotation"]).to(dev)
        opacity_t = torch.from_numpy(arrays["opacity"]).to(dev)
        f_dc_t = torch.from_numpy(arrays["features_dc"]).to(dev)
        f_rest_t = torch.from_numpy(arrays["features_rest"]).to(dev)

        # Geometry & opacity are ALWAYS frozen buffers (never trainable)
        self.register_buffer("_xyz", xyz_t)
        self.register_buffer("_scaling", scaling_t)
        self.register_buffer("_rotation", rotation_t)
        self.register_buffer("_opacity", opacity_t)

        # Precompute activated static geometry once for zero per-iter overhead
        self.register_buffer("_scales_act", torch.exp(scaling_t))
        self.register_buffer("_rotations_act", torch.nn.functional.normalize(rotation_t, dim=-1))
        self.register_buffer("_opacity_act", torch.sigmoid(opacity_t))

        if mode == "frozen_geom":
            self._features_dc = nn.Parameter(f_dc_t.clone().requires_grad_(True))
            self._features_rest = nn.Parameter(f_rest_t.clone().requires_grad_(True))
        else:
            self.register_buffer("_features_dc", f_dc_t)
            self.register_buffer("_features_rest", f_rest_t)

    @property
    def num_points(self) -> int:
        return int(self._xyz.shape[0])

    def geometry_snapshot(self) -> dict[str, torch.Tensor]:
        """Return detached CPU copies of frozen geometry tensors for drift auditing."""
        return {
            "xyz": self._xyz.detach().cpu().clone(),
            "scaling": self._scaling.detach().cpu().clone(),
            "rotation": self._rotation.detach().cpu().clone(),
            "opacity": self._opacity.detach().cpu().clone(),
        }

    def compute_geometry_drift_l2(self, snapshot: dict[str, torch.Tensor]) -> float:
        """Compute total L2 parameter drift across geometry buffers vs. an initial snapshot."""
        total_sq = 0.0
        for key, cur in (
            ("xyz", self._xyz),
            ("scaling", self._scaling),
            ("rotation", self._rotation),
            ("opacity", self._opacity),
        ):
            diff = cur.detach().cpu() - snapshot[key]
            total_sq += float(diff.pow(2).sum().item())
        return math.sqrt(total_sq)

    def get_render_tensors(
        self,
        cam_name: Optional[str] = None,
        appearance_adapter: Optional["AppearanceAdapter"] = None,
        target_sh_degree: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return activated ``(xyz, scales, rotations, opacity, shs)`` ready for rasterization."""
        f_dc = self._features_dc
        if appearance_adapter is not None:
            f_dc = appearance_adapter.apply_sh_dc(f_dc, cam_name=cam_name)
        shs = torch.cat((f_dc, self._features_rest), dim=1)

        if target_sh_degree is not None and target_sh_degree != self.max_sh_degree:
            target_k = (target_sh_degree + 1) ** 2
            cur_k = shs.shape[1]
            if cur_k > target_k:
                shs = shs[:, :target_k, :]
            elif cur_k < target_k:
                pad = torch.zeros(
                    (shs.shape[0], target_k - cur_k, 3),
                    dtype=shs.dtype,
                    device=shs.device,
                )
                shs = torch.cat((shs, pad), dim=1)

        return self._xyz, self._scales_act, self._rotations_act, self._opacity_act, shs

    def get_color_parameters(self) -> list[nn.Parameter]:
        """Return trainable SH color parameters (non-empty only in ``frozen_geom`` mode)."""
        if self.mode == "frozen_geom":
            return [self._features_dc, self._features_rest]
        return []


class AppearanceAdapter(nn.Module):
    """Lightweight per-run or per-camera photometric adapter in SH-DC space.

    Applies ``f_dc_adapted = f_dc * gain + bias`` where ``gain = exp(log_gain)`` is
    clamped to ``[min_gain, max_gain]`` and ``bias`` is clamped to ``[-max_bias, max_bias]``.
    Initialized to exact identity (``gain = 1``, ``bias = 0``).
    """

    def __init__(
        self,
        mode: str = "per_camera_affine",
        cam_names: Optional[Sequence[str]] = None,
        min_gain: float = 0.7,
        max_gain: float = 1.3,
        max_bias: float = 0.3,
    ) -> None:
        super().__init__()
        if mode not in ("none", "global_affine", "per_camera_affine"):
            raise ValueError(
                f"AppearanceAdapter mode must be 'none', 'global_affine', or 'per_camera_affine', got {mode!r}"
            )
        self.mode = mode
        self.min_gain = float(min_gain)
        self.max_gain = float(max_gain)
        self.max_bias = float(max_bias)

        unique_cams = sorted({str(c) for c in (cam_names or []) if str(c)})
        self.cam_names: list[str] = unique_cams
        self.cam_to_idx: dict[str, int] = {c: i for i, c in enumerate(self.cam_names)}

        if mode == "none":
            self.log_gain = None
            self.bias = None
        elif mode == "global_affine" or not self.cam_names:
            self.log_gain = nn.Parameter(torch.zeros((1, 1, 3), dtype=torch.float32))
            self.bias = nn.Parameter(torch.zeros((1, 1, 3), dtype=torch.float32))
        else:
            n_cams = len(self.cam_names)
            self.log_gain = nn.Parameter(torch.zeros((n_cams, 1, 3), dtype=torch.float32))
            self.bias = nn.Parameter(torch.zeros((n_cams, 1, 3), dtype=torch.float32))

    def _effective_gain_bias(
        self, cam_name: Optional[str] = None
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.mode == "none" or self.log_gain is None or self.bias is None:
            return None, None
        gain_all = torch.exp(self.log_gain).clamp(self.min_gain, self.max_gain)
        bias_all = self.bias.clamp(-self.max_bias, self.max_bias)
        if self.mode == "global_affine" or gain_all.shape[0] == 1:
            return gain_all[0:1], bias_all[0:1]
        if cam_name is not None and cam_name in self.cam_to_idx:
            idx = self.cam_to_idx[cam_name]
            return gain_all[idx : idx + 1], bias_all[idx : idx + 1]
        # Unknown/novel camera falls back to mean across calibrated cameras
        return gain_all.mean(dim=0, keepdim=True), bias_all.mean(dim=0, keepdim=True)

    def apply_sh_dc(
        self, features_dc: torch.Tensor, cam_name: Optional[str] = None
    ) -> torch.Tensor:
        """Transform background SH-DC tensor ``[N, 1, 3]`` without mutating it in-place."""
        gain, bias = self._effective_gain_bias(cam_name=cam_name)
        if gain is None or bias is None:
            return features_dc
        return features_dc * gain.to(features_dc.device) + bias.to(features_dc.device)

    def regularization_loss(self, lambda_reg: float = 0.01) -> torch.Tensor:
        """L2 prior anchoring ``gain -> 1`` and ``bias -> 0``."""
        if self.mode == "none" or self.log_gain is None or self.bias is None or lambda_reg <= 0.0:
            dev = self.log_gain.device if self.log_gain is not None else torch.device("cpu")
            return torch.tensor(0.0, device=dev)
        gain = torch.exp(self.log_gain).clamp(self.min_gain, self.max_gain)
        bias = self.bias.clamp(-self.max_bias, self.max_bias)
        return float(lambda_reg) * ((gain - 1.0).pow(2).mean() + bias.pow(2).mean())

    def get_summary(self) -> dict[str, Any]:
        """Return JSON-serializable summary of learned appearance parameters."""
        summary: dict[str, Any] = {
            "mode": self.mode,
            "cam_names": list(self.cam_names),
            "min_gain": self.min_gain,
            "max_gain": self.max_gain,
            "max_bias": self.max_bias,
        }
        if self.mode == "none" or self.log_gain is None or self.bias is None:
            summary["params"] = {}
            return summary
        with torch.no_grad():
            gain = torch.exp(self.log_gain).clamp(self.min_gain, self.max_gain).detach().cpu().numpy()
            bias = self.bias.clamp(-self.max_bias, self.max_bias).detach().cpu().numpy()
        if self.mode == "global_affine" or not self.cam_names:
            summary["params"] = {
                "global": {
                    "gain": [round(float(x), 5) for x in gain[0, 0]],
                    "bias": [round(float(x), 5) for x in bias[0, 0]],
                }
            }
        else:
            summary["params"] = {
                name: {
                    "gain": [round(float(x), 5) for x in gain[i, 0]],
                    "bias": [round(float(x), 5) for x in bias[i, 0]],
                }
                for i, name in enumerate(self.cam_names)
            }
        return summary


def filter_pcd_to_roi(
    pcd: Optional[BasicPointCloud],
    roi_bbox: Sequence[float],
    pad_m: float = 0.05,
    min_points: int = 256,
    fallback_n_points: int = 4096,
    seed: int = 6666,
) -> BasicPointCloud:
    """Filter a scene point cloud to the padded ROI bbox; supplement with uniform ROI
    samples if fewer than ``min_points`` fall inside the box.
    """
    b = [float(v) for v in roi_bbox]
    if len(b) != 6:
        raise ValueError(f"roi_bbox must have 6 floats [xmin,ymin,zmin,xmax,ymax,zmax], got {roi_bbox!r}")
    lo = np.array(b[:3], dtype=np.float32) - float(pad_m)
    hi = np.array(b[3:], dtype=np.float32) + float(pad_m)

    if pcd is not None and len(pcd.points) > 0:
        pts = np.asarray(pcd.points, dtype=np.float32)
        cols = np.asarray(pcd.colors, dtype=np.float32)
        norms = np.asarray(pcd.normals, dtype=np.float32) if pcd.normals is not None else np.zeros_like(pts)
        mask = np.all((pts >= lo) & (pts <= hi), axis=1)
        pts_in = pts[mask]
        cols_in = cols[mask]
        norms_in = norms[mask]
        if len(pts_in) >= min_points:
            return BasicPointCloud(points=pts_in, colors=cols_in, normals=norms_in)
    else:
        pts_in = np.zeros((0, 3), dtype=np.float32)
        cols_in = np.zeros((0, 3), dtype=np.float32)
        norms_in = np.zeros((0, 3), dtype=np.float32)

    n_add = max(int(fallback_n_points) - len(pts_in), int(min_points))
    sampled = sample_roi_pcd(roi_bbox, n_points=n_add, pad_m=pad_m, seed=seed)
    if len(pts_in) == 0:
        return sampled
    return BasicPointCloud(
        points=np.concatenate([pts_in, sampled.points], axis=0),
        colors=np.concatenate([cols_in, sampled.colors], axis=0),
        normals=np.concatenate([norms_in, sampled.normals], axis=0),
    )


def sample_roi_pcd(
    roi_bbox: Sequence[float],
    n_points: int = 4096,
    pad_m: float = 0.05,
    seed: int = 6666,
) -> BasicPointCloud:
    """Sample a uniform random point cloud inside the padded ROI bounding box."""
    b = [float(v) for v in roi_bbox]
    if len(b) != 6:
        raise ValueError(f"roi_bbox must have 6 floats, got {roi_bbox!r}")
    lo = np.array(b[:3], dtype=np.float32) - float(pad_m)
    hi = np.array(b[3:], dtype=np.float32) + float(pad_m)
    rng = np.random.default_rng(int(seed))
    pts = rng.uniform(lo, hi, size=(int(n_points), 3)).astype(np.float32)
    cols = np.full((int(n_points), 3), 0.5, dtype=np.float32)
    norms = np.zeros((int(n_points), 3), dtype=np.float32)
    return BasicPointCloud(points=pts, colors=cols, normals=norms)


def save_background_ref(
    out_dir: str | Path,
    bg_branch: StaticBackgroundBranch,
    n_fg_points: int,
) -> Path:
    """Write ``background_ref.json`` pointing to the immutable background asset."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "bg_id": bg_branch.bg_id,
        "bg_asset_dir": str(bg_branch.asset_dir),
        "ply_sha256": bg_branch.ply_sha256,
        "background_mode": bg_branch.mode,
        "n_bg_points": bg_branch.num_points,
        "n_fg_points": int(n_fg_points),
        "roi_bbox": list(bg_branch.roi_bbox) if bg_branch.roi_bbox is not None else None,
    }
    ref_path = out_dir / BACKGROUND_REF_FILENAME
    ref_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return ref_path


def load_background_ref(search_dir: str | Path) -> Optional[dict[str, Any]]:
    """Load ``background_ref.json`` if present in ``search_dir``."""
    ref_path = Path(search_dir) / BACKGROUND_REF_FILENAME
    if not ref_path.is_file():
        return None
    return json.loads(ref_path.read_text(encoding="utf-8"))


def compare_sparse_calibration(
    bg_sparse_dir: str | Path,
    dyn_sparse_dir: str | Path,
) -> dict[str, Any]:
    """Compare COLMAP ``cameras.bin`` & ``images.bin`` between background asset and dynamic run.

    Reports per-camera translation drift (mm), rotation drift (deg), and intrinsics max
    absolute parameter difference.
    """
    from scene.colmap_loader import (
        qvec2rotmat,
        read_extrinsics_binary,
        read_intrinsics_binary,
    )

    bg_sparse = Path(bg_sparse_dir)
    dyn_sparse = Path(dyn_sparse_dir)
    bg_ext = read_extrinsics_binary(str(bg_sparse / "images.bin"))
    bg_int = read_intrinsics_binary(str(bg_sparse / "cameras.bin"))
    dyn_ext = read_extrinsics_binary(str(dyn_sparse / "images.bin"))
    dyn_int = read_intrinsics_binary(str(dyn_sparse / "cameras.bin"))

    bg_by_name = {os.path.basename(img.name): img for img in bg_ext.values()}
    dyn_by_name = {os.path.basename(img.name): img for img in dyn_ext.values()}

    missing_in_dyn = sorted(set(bg_by_name) - set(dyn_by_name))
    extra_in_dyn = sorted(set(dyn_by_name) - set(bg_by_name))
    common = sorted(set(bg_by_name) & set(dyn_by_name))

    max_trans_mm = 0.0
    max_rot_deg = 0.0
    max_intr_diff = 0.0
    per_camera: dict[str, Any] = {}

    for name in common:
        b_img = bg_by_name[name]
        d_img = dyn_by_name[name]
        R_b = qvec2rotmat(b_img.qvec)
        R_d = qvec2rotmat(d_img.qvec)
        # Camera center C = -R^T t
        c_b = -R_b.T @ b_img.tvec
        c_d = -R_d.T @ d_img.tvec
        trans_mm = float(np.linalg.norm(c_d - c_b) * 1000.0)
        R_rel = R_b.T @ R_d
        cos_theta = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
        rot_deg = float(math.degrees(math.acos(cos_theta)))

        b_cam = bg_int.get(b_img.camera_id)
        d_cam = dyn_int.get(d_img.camera_id)
        intr_diff = 0.0
        intr_model_match = True
        if b_cam is not None and d_cam is not None:
            intr_model_match = (
                b_cam.model == d_cam.model
                and b_cam.width == d_cam.width
                and b_cam.height == d_cam.height
            )
            if len(b_cam.params) == len(d_cam.params):
                intr_diff = float(np.max(np.abs(np.asarray(b_cam.params) - np.asarray(d_cam.params))))
            else:
                intr_diff = float("inf")

        max_trans_mm = max(max_trans_mm, trans_mm)
        max_rot_deg = max(max_rot_deg, rot_deg)
        max_intr_diff = max(max_intr_diff, intr_diff)
        per_camera[name] = {
            "translation_mm": round(trans_mm, 4),
            "rotation_deg": round(rot_deg, 4),
            "intrinsics_max_diff": round(intr_diff, 6) if math.isfinite(intr_diff) else None,
            "intrinsics_model_match": intr_model_match,
        }

    exact = (
        not missing_in_dyn
        and max_trans_mm < 1e-3
        and max_rot_deg < 1e-3
        and max_intr_diff < 1e-5
    )
    return {
        "cameras_compared": len(common),
        "missing_in_dynamic": missing_in_dyn,
        "extra_in_dynamic": extra_in_dyn,
        "max_translation_mm": round(max_trans_mm, 4),
        "max_rotation_deg": round(max_rot_deg, 4),
        "max_intrinsics_diff": round(max_intr_diff, 6) if math.isfinite(max_intr_diff) else None,
        "calibration_exact_match": exact,
        "per_camera": per_camera,
    }


def project_roi_bbox_to_static_mask(
    viewpoint_camera: Any,
    roi_bbox: Optional[Sequence[float]],
    pad_m: float = 0.05,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Return a float32 mask ``[1, H, W]`` where ``1.0`` = static background pixels
    outside the 2D projection of the padded 3D ``roi_bbox`` and ``0.0`` = ROI region.
    """
    H = int(viewpoint_camera.image_height)
    W = int(viewpoint_camera.image_width)
    mask = torch.ones((1, H, W), dtype=torch.float32, device=device)
    if roi_bbox is None or len(roi_bbox) != 6:
        return mask

    b = [float(v) for v in roi_bbox]
    xs = [b[0] - pad_m, b[3] + pad_m]
    ys = [b[1] - pad_m, b[4] + pad_m]
    zs = [b[2] - pad_m, b[5] + pad_m]
    corners = torch.tensor(
        [[x, y, z, 1.0] for x in xs for y in ys for z in zs],
        dtype=torch.float32,
        device=device,
    )  # [8, 4]

    proj = viewpoint_camera.full_proj_transform.to(device=device, dtype=torch.float32)
    clip = corners @ proj  # [8, 4]
    w = clip[:, 3:4].clamp(min=1e-6)
    ndc = clip[:, :2] / w  # [-1, 1]
    u = ((ndc[:, 0] + 1.0) * 0.5 * W).clamp(0, W - 1)
    v = ((ndc[:, 1] + 1.0) * 0.5 * H).clamp(0, H - 1)

    u0 = int(math.floor(float(u.min().item())))
    u1 = int(math.ceil(float(u.max().item()))) + 1
    v0 = int(math.floor(float(v.min().item())))
    v1 = int(math.ceil(float(v.max().item()))) + 1
    mask[:, max(0, v0) : min(H, v1), max(0, u0) : min(W, u1)] = 0.0
    return mask


def _extract_cam_name(viewpoint_cam: Any) -> str:
    name = getattr(viewpoint_cam, "cam_name", None) or getattr(viewpoint_cam, "image_name", None)
    if name:
        return str(name).split("_")[0]
    return f"cam{int(getattr(viewpoint_cam, 'uid', 0)):02d}"


def verify_and_fit_background_alignment(
    bg_branch: StaticBackgroundBranch,
    appearance_adapter: AppearanceAdapter,
    train_cameras: Any,
    pipe: Any,
    background_color: torch.Tensor,
    roi_bbox: Optional[Sequence[float]] = None,
    pad_m: float = 0.05,
    source_path: Optional[str | Path] = None,
    warmup_iters: int = 150,
    lr: float = 0.005,
    lambda_reg: float = 0.01,
    min_psnr: float = 20.0,
    enforce_gate: bool = True,
    out_report_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Pre-flight registration check + static-region appearance warmup before dynamic training.

    1. Compares ``sparse_/`` calibration against the background asset if both exist.
    2. Selects one frame (earliest timestamp) per camera from ``train_cameras``.
    3. Computes pre-fit static-region PSNR/L1 rendering only ``bg_branch``.
    4. Fits ``appearance_adapter`` for ``warmup_iters`` on static pixels (outside projected ROI).
    5. Computes post-fit static-region PSNR/L1 and writes ``bg_alignment_report.json``.
    """
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    report: dict[str, Any] = {
        "bg_id": bg_branch.bg_id,
        "bg_ply_sha256": bg_branch.ply_sha256,
        "appearance_mode": appearance_adapter.mode,
        "warmup_iters": int(warmup_iters),
        "min_psnr_gate": float(min_psnr),
        "calibration": None,
        "per_camera": {},
    }

    bg_sparse = bg_branch.asset_dir / "sparse_"
    if source_path is not None:
        dyn_sparse = Path(source_path) / "sparse_"
        if bg_sparse.is_dir() and dyn_sparse.is_dir():
            try:
                report["calibration"] = compare_sparse_calibration(bg_sparse, dyn_sparse)
            except Exception as e:
                report["calibration"] = {"error": str(e)}

    # Pick one representative (earliest) view per camera
    per_cam_views: dict[str, Any] = {}
    n_cams_total = len(train_cameras)
    for idx in range(n_cams_total):
        cam = train_cameras[idx]
        cname = _extract_cam_name(cam)
        t_val = float(getattr(cam, "time", 0.0))
        if cname not in per_cam_views or t_val < float(getattr(per_cam_views[cname], "time", 1e9)):
            per_cam_views[cname] = cam
        if len(per_cam_views) >= 32 and idx > 64:
            break

    def _render_bg_only(view: Any, cname: str) -> torch.Tensor:
        xyz_bg, scales_bg, rots_bg, op_bg, shs_bg = bg_branch.get_render_tensors(
            cam_name=cname, appearance_adapter=appearance_adapter
        )
        screenspace = torch.zeros_like(xyz_bg, requires_grad=False)
        tanfovx = math.tan(view.FoVx * 0.5)
        tanfovy = math.tan(view.FoVy * 0.5)
        settings = GaussianRasterizationSettings(
            image_height=int(view.image_height),
            image_width=int(view.image_width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=background_color,
            scale_modifier=1.0,
            viewmatrix=view.world_view_transform.cuda(),
            projmatrix=view.full_proj_transform.cuda(),
            sh_degree=bg_branch.active_sh_degree,
            campos=view.camera_center.cuda(),
            prefiltered=False,
            debug=getattr(pipe, "debug", False),
        )
        rasterizer = GaussianRasterizer(raster_settings=settings)
        img, _, _ = rasterizer(
            means3D=xyz_bg,
            means2D=screenspace,
            shs=shs_bg,
            colors_precomp=None,
            opacities=op_bg,
            scales=scales_bg,
            rotations=rots_bg,
            cov3D_precomp=None,
        )
        return img

    static_masks: dict[str, torch.Tensor] = {}
    gt_imgs: dict[str, torch.Tensor] = {}
    for cname, view in per_cam_views.items():
        gt = view.original_image[:3].cuda()
        gt_imgs[cname] = gt
        static_masks[cname] = project_roi_bbox_to_static_mask(
            view, roi_bbox=roi_bbox, pad_m=pad_m, device=gt.device
        )

    def _eval_static() -> dict[str, dict[str, float]]:
        metrics: dict[str, dict[str, float]] = {}
        with torch.no_grad():
            for cname, view in per_cam_views.items():
                pred = torch.clamp(_render_bg_only(view, cname), 0.0, 1.0)
                gt = torch.clamp(gt_imgs[cname], 0.0, 1.0)
                m = static_masks[cname]
                denom = m.sum().clamp(min=1.0) * 3.0
                l1 = float(((pred - gt).abs() * m).sum().item() / denom.item())
                mse = float((((pred - gt) ** 2) * m).sum().item() / denom.item())
                psnr_val = float(-10.0 * math.log10(max(mse, 1e-10)))
                metrics[cname] = {"static_l1": round(l1, 6), "static_psnr": round(psnr_val, 3)}
        return metrics

    pre_metrics = _eval_static()

    trainable_params = [p for p in appearance_adapter.parameters() if p.requires_grad]
    if warmup_iters > 0 and trainable_params and per_cam_views:
        opt_app = torch.optim.Adam(trainable_params, lr=float(lr))
        cam_items = list(per_cam_views.items())
        for step in range(int(warmup_iters)):
            cname, view = cam_items[step % len(cam_items)]
            opt_app.zero_grad(set_to_none=True)
            pred = _render_bg_only(view, cname)
            gt = gt_imgs[cname]
            m = static_masks[cname]
            denom = m.sum().clamp(min=1.0) * 3.0
            loss_static = ((pred - gt).abs() * m).sum() / denom
            loss_reg = appearance_adapter.regularization_loss(lambda_reg=lambda_reg)
            (loss_static + loss_reg).backward()
            opt_app.step()

    post_metrics = _eval_static()

    pre_psnrs = [v["static_psnr"] for v in pre_metrics.values()]
    post_psnrs = [v["static_psnr"] for v in post_metrics.values()]
    report["pre_fit_mean_static_psnr"] = round(float(np.mean(pre_psnrs)), 3) if pre_psnrs else 0.0
    report["post_fit_mean_static_psnr"] = round(float(np.mean(post_psnrs)), 3) if post_psnrs else 0.0
    report["appearance_summary"] = appearance_adapter.get_summary()
    for cname in sorted(per_cam_views):
        report["per_camera"][cname] = {
            "pre_fit": pre_metrics[cname],
            "post_fit": post_metrics[cname],
        }

    passed = (not post_psnrs) or (report["post_fit_mean_static_psnr"] >= float(min_psnr))
    report["gate_passed"] = bool(passed)

    if out_report_path is not None:
        out_p = Path(out_report_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if enforce_gate and not passed:
        raise RuntimeError(
            f"[BG ALIGNMENT GATE FAILED] Static-region mean PSNR after appearance warmup is "
            f"{report['post_fit_mean_static_psnr']:.2f} dB < {min_psnr:.2f} dB threshold "
            f"(pre-fit={report['pre_fit_mean_static_psnr']:.2f} dB). "
            f"Check rig calibration / coordinate frame in {out_report_path or 'bg_alignment_report.json'}."
        )
    return report
