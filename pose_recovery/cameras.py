"""Standalone COLMAP camera reader, multi-scale frame loader, and BG-subtraction masks."""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image


CAMERA_MODEL_NUM_PARAMS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
}


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = [float(v) for v in qvec]
    return np.array(
        [
            [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
            [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
            [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
        ],
        dtype=np.float64,
    )


def focal2fov(focal: float, pixels: int) -> float:
    return 2.0 * math.atan(pixels / (2.0 * focal))


def get_world2view(R: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Match ``core/utils/graphics_utils.py:getWorld2View2`` (R is transposed C2W)."""
    Rt = np.zeros((4, 4), dtype=np.float32)
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = T
    Rt[3, 3] = 1.0
    return Rt


def get_projection_matrix(znear: float, zfar: float, fovX: float, fovY: float) -> torch.Tensor:
    tanHalfFovY = math.tan(fovY * 0.5)
    tanHalfFovX = math.tan(fovX * 0.5)
    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4, dtype=torch.float32)
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


@dataclass
class CameraView:
    cam_name: str
    width: int
    height: int
    FoVx: float
    FoVy: float
    R: np.ndarray  # (3, 3) transposed COLMAP R, matching 3DGS convention
    T: np.ndarray  # (3,)
    world_view_transform: torch.Tensor
    projection_matrix: torch.Tensor
    full_proj_transform: torch.Tensor
    camera_center: torch.Tensor
    znear: float = 0.01
    zfar: float = 100.0

    def to(self, device: str | torch.device) -> "CameraView":
        dev = torch.device(device)
        return CameraView(
            cam_name=self.cam_name,
            width=self.width,
            height=self.height,
            FoVx=self.FoVx,
            FoVy=self.FoVy,
            R=self.R,
            T=self.T,
            world_view_transform=self.world_view_transform.to(dev),
            projection_matrix=self.projection_matrix.to(dev),
            full_proj_transform=self.full_proj_transform.to(dev),
            camera_center=self.camera_center.to(dev),
            znear=self.znear,
            zfar=self.zfar,
        )

    def scaled_hw(self, scale: float) -> Tuple[int, int]:
        h = max(16, int(round(self.height * scale)))
        w = max(16, int(round(self.width * scale)))
        return h, w


def _read_cameras_binary(path: Path) -> Dict[int, dict]:
    cams: Dict[int, dict] = {}
    with path.open("rb") as f:
        num = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num):
            cid, mid, w, h = struct.unpack("<iiQQ", f.read(24))
            mname, nparams = CAMERA_MODEL_NUM_PARAMS[mid]
            params = struct.unpack(f"<{nparams}d", f.read(8 * nparams))
            cams[cid] = {
                "id": cid,
                "model_id": mid,
                "model": mname,
                "width": int(w),
                "height": int(h),
                "params": np.array(params, dtype=np.float64),
            }
    return cams


def _read_images_binary(path: Path) -> Dict[int, dict]:
    images: Dict[int, dict] = {}
    with path.open("rb") as f:
        num = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num):
            prop = struct.unpack("<idddddddi", f.read(64))
            image_id = prop[0]
            qvec = np.array(prop[1:5], dtype=np.float64)
            tvec = np.array(prop[5:8], dtype=np.float64)
            camera_id = prop[8]
            chars = []
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                chars.append(c)
            name = b"".join(chars).decode("utf-8")
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * num_pts2d, 1)
            images[image_id] = {
                "id": image_id,
                "qvec": qvec,
                "tvec": tvec,
                "camera_id": camera_id,
                "name": name,
            }
    return images


def _colmap_image_name_to_cam_name(image_name: str) -> str:
    """Map COLMAP image name (e.g. ``image1.jpg`` or ``cam01.jpg``) to ``cam01``."""
    stem = Path(image_name).stem
    m = re.search(r"(\d+)$", stem)
    if m:
        idx = int(m.group(1))
        return f"cam{idx:02d}"
    return stem


def load_colmap_cameras(
    scene_dir: str | Path,
    cam_names: Optional[Sequence[str]] = None,
    device: str | torch.device = "cpu",
) -> List[CameraView]:
    """Load calibrated cameras from ``<scene_dir>/sparse_/{cameras.bin,images.bin}``."""
    scene_path = Path(scene_dir)
    sparse_dir = scene_path / "sparse_"
    if not sparse_dir.is_dir():
        sparse_dir = scene_path / "sparse" / "0"
    cams_bin = _read_cameras_binary(sparse_dir / "cameras.bin")
    imgs_bin = _read_images_binary(sparse_dir / "images.bin")

    views: List[CameraView] = []
    for img in imgs_bin.values():
        cam_name = _colmap_image_name_to_cam_name(img["name"])
        if cam_names is not None and cam_name not in cam_names:
            continue
        intr = cams_bin[img["camera_id"]]
        width = intr["width"]
        height = intr["height"]
        params = intr["params"]
        fx = float(params[0])
        fy = float(params[1]) if intr["model"] in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV") else fx
        fovx = focal2fov(fx, width)
        fovy = focal2fov(fy, height)

        R = np.transpose(qvec2rotmat(img["qvec"]))
        T = np.array(img["tvec"], dtype=np.float64)

        w2v = torch.from_numpy(get_world2view(R, T)).transpose(0, 1).contiguous()
        proj = get_projection_matrix(0.01, 100.0, fovx, fovy).transpose(0, 1).contiguous()
        full_proj = (w2v.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
        cam_center = torch.linalg.inv(w2v)[3, :3]

        views.append(
            CameraView(
                cam_name=cam_name,
                width=width,
                height=height,
                FoVx=fovx,
                FoVy=fovy,
                R=R,
                T=T,
                world_view_transform=w2v,
                projection_matrix=proj,
                full_proj_transform=full_proj,
                camera_center=cam_center,
            ).to(device)
        )

    views.sort(key=lambda c: c.cam_name)
    return views


def load_frame_rgb(
    scene_dir: str | Path,
    cam_name: str,
    frame_idx: int,
    target_hw: Tuple[int, int],
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Load 1-based ``frame_{frame_idx:05d}.jpg`` (or ``.png``) resized to ``target_hw`` -> ``(3, H, W)``."""
    cam_dir = Path(scene_dir) / cam_name
    cand = cam_dir / f"frame_{frame_idx:05d}.jpg"
    if not cand.is_file():
        cand = cam_dir / f"frame_{frame_idx:05d}.png"
    if not cand.is_file():
        # Fallback: sort files and pick 1-based index
        files = sorted([p for p in cam_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        if not files:
            raise FileNotFoundError(f"No frame images found in {cam_dir}")
        cand = files[max(0, min(frame_idx - 1, len(files) - 1))]

    h, w = target_hw
    with Image.open(cand) as im:
        im = im.convert("RGB")
        if im.size != (w, h):
            im = im.resize((w, h), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().to(device)


def estimate_fg_mask_from_bg_diff(
    obs_rgb: torch.Tensor,
    bg_rgb: torch.Tensor,
    threshold: float = 0.08,
    morph_radius: int = 2,
) -> torch.Tensor:
    """Estimate a clean binary foreground mask ``(1, H, W)`` via RGB difference against static BG."""
    from scipy.ndimage import binary_closing, binary_opening

    diff = (obs_rgb.detach().cpu() - bg_rgb.detach().cpu()).abs().mean(dim=0).numpy()
    mask = diff > threshold
    if morph_radius > 0:
        struct_el = np.ones((2 * morph_radius + 1, 2 * morph_radius + 1), dtype=bool)
        mask = binary_opening(mask, structure=struct_el)
        mask = binary_closing(mask, structure=struct_el)
    return torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).to(obs_rgb.device)
