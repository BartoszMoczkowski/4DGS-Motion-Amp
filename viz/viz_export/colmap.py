"""Self-contained COLMAP binary camera/image reader for 4DGS multipleview scenes."""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np

# COLMAP camera model ID -> (name, num_params, has_two_focals)
_CAMERA_MODELS: dict[int, tuple[str, int, bool]] = {
    0: ("SIMPLE_PINHOLE", 3, False),
    1: ("PINHOLE", 4, True),
    2: ("SIMPLE_RADIAL", 4, False),
    3: ("RADIAL", 5, False),
    4: ("OPENCV", 8, True),
    5: ("OPENCV_FISHEYE", 8, True),
    6: ("FULL_OPENCV", 12, True),
    7: ("FOV", 5, True),
    8: ("SIMPLE_RADIAL_FISHEYE", 4, False),
    9: ("RADIAL_FISHEYE", 5, False),
    10: ("THIN_PRISM_FISHEYE", 12, True),
}


def _qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = float(qvec[0]), float(qvec[1]), float(qvec[2]), float(qvec[3])
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def _read_cameras_binary(path: Path) -> dict[int, dict[str, Any]]:
    cameras: dict[int, dict[str, Any]] = {}
    with open(path, "rb") as fid:
        (num_cameras,) = struct.unpack("<Q", fid.read(8))
        for _ in range(num_cameras):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", fid.read(24))
            model_name, num_params, two_focals = _CAMERA_MODELS.get(
                model_id, ("UNKNOWN", 4, True)
            )
            params = struct.unpack(f"<{num_params}d", fid.read(8 * num_params))
            fx = float(params[0])
            fy = float(params[1]) if (two_focals and len(params) >= 2) else fx
            cameras[cam_id] = {
                "id": cam_id,
                "model": model_name,
                "width": int(width),
                "height": int(height),
                "fx": fx,
                "fy": fy,
                "fov_y": float(2.0 * math.atan(height / (2.0 * fy))) if fy > 0 else math.radians(50.0),
                "fov_x": float(2.0 * math.atan(width / (2.0 * fx))) if fx > 0 else math.radians(50.0),
            }
    return cameras


def _read_images_binary(path: Path) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    with open(path, "rb") as fid:
        (num_images,) = struct.unpack("<Q", fid.read(8))
        for _ in range(num_images):
            props = struct.unpack("<idddddddi", fid.read(64))
            image_id = int(props[0])
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = int(props[8])
            name_bytes = bytearray()
            while True:
                ch = fid.read(1)
                if not ch or ch == b"\x00":
                    break
                name_bytes.extend(ch)
            image_name = name_bytes.decode("utf-8", errors="replace")
            (num_points2d,) = struct.unpack("<Q", fid.read(8))
            fid.seek(24 * num_points2d, os.SEEK_CUR)
            images.append(
                {
                    "id": image_id,
                    "qvec": qvec,
                    "tvec": tvec,
                    "camera_id": camera_id,
                    "name": image_name,
                }
            )
    return images


def _cam_label(image_name: str, fallback_idx: int) -> str:
    stem = Path(image_name).stem
    digits = "".join(c for c in stem if c.isdigit())
    if digits:
        return f"cam{int(digits):02d}"
    return stem or f"cam{fallback_idx + 1:02d}"


def load_colmap_cameras(sparse_dir: Path) -> list[dict[str, Any]]:
    """Read COLMAP `cameras.bin` and `images.bin` into world-space camera descriptors.

    COLMAP convention: X_cam = R_w2c @ X_world + t_w2c, with +X right, +Y down, +Z forward.
    Returned dicts contain:
      - name: str (e.g. "cam01")
      - position: [x, y, z] in world coordinates
      - forward: [x, y, z] unit vector in world coordinates
      - up: [x, y, z] unit vector in world coordinates (COLMAP -Y)
      - right: [x, y, z] unit vector in world coordinates (COLMAP +X)
      - fov_y: float (radians)
      - width, height: int
    """
    cams_bin = sparse_dir / "cameras.bin"
    imgs_bin = sparse_dir / "images.bin"
    if not cams_bin.is_file() or not imgs_bin.is_file():
        return []

    intrinsics = _read_cameras_binary(cams_bin)
    images = _read_images_binary(imgs_bin)

    result: list[dict[str, Any]] = []
    for idx, img in enumerate(images):
        intr = intrinsics.get(img["camera_id"])
        if intr is None and intrinsics:
            intr = next(iter(intrinsics.values()))
        if intr is None:
            continue

        R_w2c = _qvec2rotmat(img["qvec"])
        t_w2c = img["tvec"]
        R_c2w = R_w2c.T
        pos = (-R_c2w @ t_w2c).astype(np.float64)

        right = R_c2w[:, 0]
        up = -R_c2w[:, 1]
        forward = R_c2w[:, 2]

        # Re-normalize for numerical cleanliness
        right = right / (np.linalg.norm(right) + 1e-12)
        up = up / (np.linalg.norm(up) + 1e-12)
        forward = forward / (np.linalg.norm(forward) + 1e-12)

        result.append(
            {
                "name": _cam_label(img["name"], idx),
                "image_name": img["name"],
                "position": [float(v) for v in pos],
                "forward": [float(v) for v in forward],
                "up": [float(v) for v in up],
                "right": [float(v) for v in right],
                "fov_y": float(intr["fov_y"]),
                "width": int(intr["width"]),
                "height": int(intr["height"]),
            }
        )

    result.sort(key=lambda c: c["name"])
    return result
