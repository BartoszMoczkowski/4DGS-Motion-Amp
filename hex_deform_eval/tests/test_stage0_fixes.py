"""Tests for Stage 0 fixes: frame_times_s population and scene undistortion."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from hex_deform_eval.stage0_timing import populate_frame_times_from_sync_manifest
from hex_deform_eval.undistort_scene import (
    read_cameras_bin,
    read_images_bin,
    undistort_scene,
    write_cameras_bin,
    write_images_bin,
)


def _write_points3d_bin(path: Path, pts: np.ndarray) -> None:
    import struct

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(pts)))
        for idx, xyz in enumerate(pts, start=1):
            f.write(struct.pack("<Q3d3BdQ", idx, float(xyz[0]), float(xyz[1]), float(xyz[2]), 128, 128, 128, 0.0, 0))


def test_populate_frame_times_preserves_existing_fields_and_gap(tmp_path: Path):
    offsets_path = tmp_path / "offsets.json"
    sync_path = tmp_path / "sync_manifest.json"
    original = {
        "scene": "demo",
        "fps": 20.0,
        "frame_count": 4,
        "reference_camera": "cam01",
        "exposure_s": 0.01,
        "mid_exposure_corrected": True,
        "offsets_s": {"cam01": 0.0, "cam02": 0.01},
        "drift_s_per_s": {"cam01": 0.0, "cam02": 0.0},
    }
    offsets_path.write_text(json.dumps(original), encoding="utf-8")
    sync = {
        "instants": [
            {"ntp_unix": 100.00, "frames": {"cam01": {"residual_ms": 0.0}, "cam02": {"residual_ms": 10.0}}},
            {"ntp_unix": 100.05, "frames": {"cam01": {"residual_ms": 0.0}, "cam02": {"residual_ms": 10.0}}},
            {"ntp_unix": 100.15, "frames": {"cam01": {"residual_ms": 0.0}, "cam02": {"residual_ms": -15.0}}},
            {"ntp_unix": 100.20, "frames": {"cam01": {"residual_ms": 0.0}, "cam02": {"residual_ms": 10.0}}},
        ]
    }
    sync_path.write_text(json.dumps(sync), encoding="utf-8")

    updated = populate_frame_times_from_sync_manifest(offsets_path, sync_path, write=True)
    reloaded = json.loads(offsets_path.read_text(encoding="utf-8"))

    for k, v in original.items():
        assert reloaded[k] == v
    assert np.allclose(reloaded["frame_times_s"]["cam01"], [0.0, 0.05, 0.15, 0.20])
    assert np.allclose(reloaded["frame_times_s"]["cam02"], [0.01, 0.06, 0.135, 0.21])
    assert updated == reloaded


def test_undistort_scene_roundtrip_simple_radial(tmp_path: Path):
    src = tmp_path / "raw_scene"
    dst = tmp_path / "undist_scene"
    (src / "sparse_").mkdir(parents=True)
    w, h = 160, 120
    fx, cx, cy, k1 = 100.0, 80.0, 60.0, -0.24

    cams = {
        1: {
            "id": 1,
            "model_id": 2,
            "model": "SIMPLE_RADIAL",
            "width": w,
            "height": h,
            "params": [fx, cx, cy, k1],
        }
    }
    write_cameras_bin(src / "sparse_" / "cameras.bin", cams)

    # 3D points in front of camera z=2.0 spanning wider off-axis rays
    xs, ys = np.meshgrid(np.linspace(-1.4, 1.4, 5), np.linspace(-1.0, 1.0, 4))
    pts = np.stack([xs.ravel(), ys.ravel(), np.full(20, 2.0)], axis=1)
    _write_points3d_bin(src / "sparse_" / "points3D.bin", pts)

    # Project with SIMPLE_RADIAL (k1 = -0.24)
    xn = pts[:, 0] / pts[:, 2]
    yn = pts[:, 1] / pts[:, 2]
    r2 = xn * xn + yn * yn
    d = 1.0 + k1 * r2
    xys = np.stack([fx * xn * d + cx, fx * yn * d + cy], axis=1)
    pids = np.arange(1, 21, dtype=np.int64)
    images = [
        {
            "id": 1,
            "qvec": np.array([1.0, 0.0, 0.0, 0.0]),
            "tvec": np.array([0.0, 0.0, 0.0]),
            "camera_id": 1,
            "name": "image1.jpg",
            "xys": xys,
            "point3D_ids": pids,
        }
    ]
    write_images_bin(src / "sparse_" / "images.bin", images)

    cam_dir = src / "cam01"
    cam_dir.mkdir(parents=True)
    img = np.full((h, w, 3), 180, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (140, 100), (20, 200, 40), 2)
    cv2.imwrite(str(cam_dir / "frame_00001.jpg"), img)
    (src / "offsets.json").write_text('{"fps": 20.0}\n', encoding="utf-8")

    report = undistort_scene(src, dst, workers=1, overwrite=True)

    assert report["reprojection_before"]["pinhole_p50"] > 3.0
    assert report["reprojection_after"]["pinhole_p99"] < 0.25
    assert report["max_out_of_bounds_fraction"] == 0.0

    out_cams = read_cameras_bin(dst / "sparse_" / "cameras.bin")
    assert out_cams[1]["model"] == "PINHOLE"
    assert out_cams[1]["params"] == [fx, fx, cx, cy]
    out_imgs = read_images_bin(dst / "sparse_" / "images.bin")
    assert len(out_imgs) == 1
    assert (dst / "cam01" / "frame_00001.jpg").is_file()
    assert (dst / "offsets.json").is_file()
