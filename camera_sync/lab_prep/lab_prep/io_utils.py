"""I/O utilities: synced capture discovery, COLMAP binary readers/writers, contact sheets."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def resolve_synced_dir(capture_dir: str | Path) -> Path:
    """Resolve the directory containing `frame_XXXXXX/camYY.jpg` from a capture root."""
    p = Path(capture_dir)
    candidates = [
        p / "synced_output" / "synced",
        p / "synced",
        p,
    ]
    for c in candidates:
        if c.is_dir() and any(c.glob("frame_*")):
            return c
    raise FileNotFoundError(
        f"Could not find synced frame_XXXXXX folders under {capture_dir}"
    )


def discover_capture(capture_dir: str | Path) -> dict[str, Any]:
    """Return sorted frame dirs, camera names, image shape, and manifest paths."""
    root = Path(capture_dir)
    synced_dir = resolve_synced_dir(root)
    frame_dirs = sorted(
        [d for d in synced_dir.iterdir() if d.is_dir() and d.name.startswith("frame_")]
    )
    if not frame_dirs:
        raise FileNotFoundError(f"No frame_* directories in {synced_dir}")

    first_frame = frame_dirs[0]
    cam_files = sorted(
        [f for f in first_frame.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    cameras = [f.stem for f in cam_files]
    ext = cam_files[0].suffix

    sample = cv2.imread(str(cam_files[0]))
    if sample is None:
        raise RuntimeError(f"Failed to read sample image {cam_files[0]}")
    h, w = sample.shape[:2]

    sync_manifest = root / "synced_output" / "sync_manifest.json"
    if not sync_manifest.is_file():
        sync_manifest = root / "sync_manifest.json"
    rec_manifest = root / "recording_manifest.json"

    fps = None
    if sync_manifest.is_file():
        try:
            with open(sync_manifest, "r", encoding="utf-8") as f:
                fps = float(json.load(f).get("fps", 0.0)) or None
        except Exception:
            fps = None

    return {
        "capture_root": root,
        "synced_dir": synced_dir,
        "frame_dirs": frame_dirs,
        "num_frames": len(frame_dirs),
        "cameras": cameras,
        "ext": ext,
        "width": w,
        "height": h,
        "fps": fps,
        "sync_manifest": sync_manifest if sync_manifest.is_file() else None,
        "recording_manifest": rec_manifest if rec_manifest.is_file() else None,
    }


def make_contact_sheet(
    images: dict[str, np.ndarray],
    out_path: str | Path,
    tile_width: int = 640,
    cols: int = 5,
    labels: dict[str, str] | None = None,
) -> Path:
    """Save a labeled grid of camera images to JPEG."""
    cams = sorted(images.keys())
    if not cams:
        raise ValueError("No images provided for contact sheet")
    sample = images[cams[0]]
    h0, w0 = sample.shape[:2]
    tile_h = int(round(tile_width * h0 / w0))

    tiles = []
    for cam in cams:
        im = images[cam]
        tile = cv2.resize(im, (tile_width, tile_h), interpolation=cv2.INTER_AREA)
        text = labels[cam] if (labels and cam in labels) else cam
        cv2.putText(
            tile,
            text,
            (12, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            tile,
            text,
            (12, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    rows = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((tile_h, tile_width, 3), dtype=np.uint8))

    grid_rows = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
    grid = np.vstack(grid_rows)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return out_path


# ---------------------------------------------------------------------------
# COLMAP binary readers / writers (aligned with scripts/prep_real_multipleview.py)
# ---------------------------------------------------------------------------

COLMAP_MODEL_NAMES = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
}


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [
                1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
                2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2],
            ],
            [
                2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1],
            ],
            [
                2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
                2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2,
            ],
        ],
        dtype=np.float64,
    )


def _read_next_bytes(fid, num_bytes: int, fmt: str, endian: str = "<"):
    return struct.unpack(endian + fmt, fid.read(num_bytes))


def read_cameras_binary(path: str | Path) -> dict[int, dict[str, Any]]:
    cameras: dict[int, dict[str, Any]] = {}
    with open(path, "rb") as fid:
        num_cameras = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            cam_id, model_id, width, height = _read_next_bytes(fid, 24, "iiQQ")
            model_name, num_params = COLMAP_MODEL_NAMES.get(model_id, ("UNKNOWN", 4))
            params = _read_next_bytes(fid, 8 * num_params, "d" * num_params)
            cameras[cam_id] = {
                "id": cam_id,
                "model_id": model_id,
                "model": model_name,
                "width": int(width),
                "height": int(height),
                "params": np.array(params, dtype=np.float64),
            }
    return cameras


def read_images_binary(path: str | Path) -> dict[int, dict[str, Any]]:
    images: dict[int, dict[str, Any]] = {}
    with open(path, "rb") as fid:
        num_images = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_images):
            prop = _read_next_bytes(fid, 64, "idddddddi")
            image_id = prop[0]
            qvec = np.array(prop[1:5], dtype=np.float64)
            tvec = np.array(prop[5:8], dtype=np.float64)
            camera_id = prop[8]
            chars = []
            ch = _read_next_bytes(fid, 1, "c")[0]
            while ch != b"\x00":
                chars.append(ch.decode("utf-8"))
                ch = _read_next_bytes(fid, 1, "c")[0]
            image_name = "".join(chars)
            num_points2D = _read_next_bytes(fid, 8, "Q")[0]
            raw_pts = _read_next_bytes(fid, 24 * num_points2D, "ddq" * num_points2D)
            xys = np.column_stack([raw_pts[0::3], raw_pts[1::3]]) if num_points2D else np.zeros((0, 2))
            point3D_ids = np.array(raw_pts[2::3], dtype=np.int64) if num_points2D else np.zeros((0,), dtype=np.int64)
            images[image_id] = {
                "id": image_id,
                "qvec": qvec,
                "tvec": tvec,
                "camera_id": camera_id,
                "name": image_name,
                "xys": xys,
                "point3D_ids": point3D_ids,
            }
    return images


def read_points3D_binary(path: str | Path) -> dict[int, dict[str, Any]]:
    points3D: dict[int, dict[str, Any]] = {}
    with open(path, "rb") as fid:
        num_points = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_points):
            prop = _read_next_bytes(fid, 43, "QdddBBBd")
            pt_id = prop[0]
            xyz = np.array(prop[1:4], dtype=np.float64)
            rgb = np.array(prop[4:7], dtype=np.uint8)
            error = float(prop[7])
            track_length = _read_next_bytes(fid, 8, "Q")[0]
            track_elems = _read_next_bytes(fid, 8 * track_length, "ii" * track_length)
            image_ids = np.array(track_elems[0::2], dtype=np.int32)
            point2D_idxs = np.array(track_elems[1::2], dtype=np.int32)
            points3D[pt_id] = {
                "id": pt_id,
                "xyz": xyz,
                "rgb": rgb,
                "error": error,
                "image_ids": image_ids,
                "point2D_idxs": point2D_idxs,
            }
    return points3D


def write_ply(path: str | Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.float32)
    n = len(xyz)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property float red\nproperty float green\nproperty float blue\n"
        "end_header\n"
    )
    normals = np.zeros_like(xyz)
    data = np.concatenate([xyz, normals, rgb], axis=1).astype("<f4")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def compute_poses_bounds(sparse_dir: str | Path) -> np.ndarray:
    """Compute LLFF poses_bounds_multipleview.npy from COLMAP sparse reconstruction."""
    cams = read_cameras_binary(os.path.join(sparse_dir, "cameras.bin"))
    imgs = read_images_binary(os.path.join(sparse_dir, "images.bin"))
    pts3d = read_points3D_binary(os.path.join(sparse_dir, "points3D.bin"))

    sorted_img_items = sorted(
        imgs.items(),
        key=lambda kv: int("".join(filter(str.isdigit, kv[1]["name"])) or "0"),
    )

    w2c_mats = []
    hwfs = []
    bottom = np.array([0, 0, 0, 1.0]).reshape([1, 4])
    for _, im in sorted_img_items:
        cam = cams[im["camera_id"]]
        h, w, f = cam["height"], cam["width"], float(cam["params"][0])
        hwfs.append(np.array([h, w, f], dtype=np.float64).reshape([3, 1]))
        R = qvec2rotmat(im["qvec"])
        t = im["tvec"].reshape([3, 1])
        m = np.concatenate([np.concatenate([R, t], 1), bottom], 0)
        w2c_mats.append(m)

    w2c_mats = np.stack(w2c_mats, 0)
    c2w_mats = np.linalg.inv(w2c_mats)

    poses = c2w_mats[:, :3, :4].transpose([1, 2, 0])
    hwf_stack = np.stack(hwfs, axis=-1)
    poses = np.concatenate([poses, hwf_stack], 1)

    # Switch to [-u, r, -t] from [r, -u, t]
    poses = np.concatenate(
        [poses[:, 1:2, :], poses[:, 0:1, :], -poses[:, 2:3, :], poses[:, 3:4, :], poses[:, 4:5, :]],
        1,
    )

    pts_arr = np.array([p["xyz"] for p in pts3d.values()], dtype=np.float64)
    id_to_idx = {im_id: i for i, (im_id, _) in enumerate(sorted_img_items)}
    vis_arr = np.zeros((len(pts3d), len(sorted_img_items)), dtype=np.int8)
    for row_idx, p in enumerate(pts3d.values()):
        for im_id in p["image_ids"]:
            col = id_to_idx.get(int(im_id))
            if col is not None:
                vis_arr[row_idx, col] = 1

    zvals = np.sum(
        -(pts_arr[:, np.newaxis, :].transpose([2, 0, 1]) - poses[:3, 3:4, :]) * poses[:3, 2:3, :],
        0,
    )

    save_arr = []
    for i in range(len(sorted_img_items)):
        zs = zvals[vis_arr[:, i] == 1, i]
        if len(zs) > 0:
            close_depth, inf_depth = float(np.percentile(zs, 0.1)), float(np.percentile(zs, 99.9))
        else:
            close_depth, inf_depth = 0.1, 1000.0
        save_arr.append(np.concatenate([poses[..., i].ravel(), np.array([close_depth, inf_depth])], 0))

    return np.array(save_arr, dtype=np.float64)
