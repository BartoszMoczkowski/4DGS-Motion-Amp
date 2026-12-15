"""Unit tests for the 4DGS visualization bundle exporter (CPU-only, synthetic fixtures)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from viz_export.exporter import UNLABELED_U16, export_run_bundle, read_gaussian_ply


def _write_synthetic_ply(path: Path, n: int = 200) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    xyz = rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float32)
    f_dc = rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float32)
    opacity_raw = rng.uniform(-5.0, 4.0, size=(n,)).astype(np.float32)
    # Force first 10 to be very low opacity so pruning is exercised
    opacity_raw[:10] = -10.0
    scale_raw = rng.uniform(-4.0, -2.0, size=(n, 3)).astype(np.float32)
    rot = rng.normal(size=(n, 4)).astype(np.float32)
    rot /= np.linalg.norm(rot, axis=1, keepdims=True)

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")

    dt = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
            ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
        ]
    )
    arr = np.zeros(n, dtype=dt)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    arr["opacity"] = opacity_raw
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = scale_raw[:, 0], scale_raw[:, 1], scale_raw[:, 2]
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = rot[:, 0], rot[:, 1], rot[:, 2], rot[:, 3]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + arr.tobytes())
    return {"xyz": xyz, "opacity_raw": opacity_raw}


def _write_synthetic_colmap(sparse_dir: Path) -> None:
    sparse_dir.mkdir(parents=True, exist_ok=True)
    # 1 PINHOLE camera (model_id=1, 4 params: fx, fy, cx, cy)
    with open(sparse_dir / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ", 1, 1, 800, 600))
        f.write(struct.pack("<4d", 600.0, 600.0, 400.0, 300.0))

    # 2 images (identity rotation, translated along +Z in cam space -> camera at (0,0,-3) and (1,0,-3))
    with open(sparse_dir / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", 2))
        for img_id, tx, name in [(1, 0.0, "cam01.png"), (2, -1.0, "cam02.png")]:
            f.write(struct.pack("<idddddddi", img_id, 1.0, 0.0, 0.0, 0.0, tx, 0.0, 3.0, 1))
            f.write(name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 0))


def test_export_synthetic_run_roundtrip(tmp_path: Path):
    run_dir = tmp_path / "demo_run"
    ply_path = run_dir / "train_out" / "point_cloud" / "iteration_3000" / "point_cloud.ply"
    n = 200
    t_len = 60
    fps = 30.0
    ply_info = _write_synthetic_ply(ply_path, n=n)

    # Create 2 rigidly oscillating parts (part 0: 3 cycles along X; part 1: 5 cycles along Y) + floaters (-1)
    labels = np.full(n, -1, dtype=np.int64)
    labels[10:110] = 0
    labels[110:200] = 1
    times = np.linspace(0.0, 1.0, t_len, endpoint=False, dtype=np.float32)
    traj = np.repeat(ply_info["xyz"][:, None, :], t_len, axis=1)
    traj[labels == 0, :, 0] += 0.1 * np.sin(2 * np.pi * 3.0 * times)[None, :]
    traj[labels == 1, :, 1] += 0.05 * np.cos(2 * np.pi * 5.0 * times)[None, :]

    np.savez(
        run_dir / "trajectories.npz",
        traj=traj,
        canonical_xyz=ply_info["xyz"],
        opacity=1.0 / (1.0 + np.exp(-ply_info["opacity_raw"])),
        times=times,
    )
    np.savez(run_dir / "segmentation.npz", points=ply_info["xyz"], labels=labels)

    sparse_dir = run_dir / "convert_out" / "data" / "multipleview" / "demo" / "sparse_"
    _write_synthetic_colmap(sparse_dir)

    (run_dir / "manifest.json").write_text(
        json.dumps({"preset": "demo", "resolved_config": {"amp": {"video_fps": fps}}, "artifacts": {}}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "bundle"
    manifest = export_run_bundle(run_dir, out_dir, n_modes=4, min_opacity=0.01)

    # First 10 low-opacity splats should be pruned
    assert manifest["n_gaussians"] <= n - 10
    assert manifest["n_frames"] == t_len
    assert manifest["n_modes"] == 4
    # Two pure sinusoids span a 2D subspace -> 4 SVD modes must explain ~100% variance
    assert manifest["motion_stats"]["variance_explained"] > 0.9999
    assert manifest["motion_stats"]["rmse"] < 1e-3

    # Verify binary file sizes match GPU alignment expectations
    n_kept = manifest["n_gaussians"]
    assert (out_dir / "splats.bin").stat().st_size == n_kept * 32
    assert (out_dir / "motion_coeffs.bin").stat().st_size == n_kept * 4 * 8

    # Verify cameras
    assert len(manifest["cameras"]) == 2
    assert manifest["cameras"][0]["name"] == "cam01"
    assert np.allclose(manifest["cameras"][0]["position"], [0.0, 0.0, -3.0], atol=1e-5)
    assert np.allclose(manifest["cameras"][1]["position"], [1.0, 0.0, -3.0], atol=1e-5)

    # Verify segmentation track & FFT dominant frequency recovery
    assert len(manifest["segmentation_tracks"]) == 1
    track = manifest["segmentation_tracks"][0]
    seg_u16 = np.frombuffer((out_dir / track["file"]).read_bytes(), dtype="<u2")
    assert seg_u16.shape == (n_kept,)
    assert set(np.unique(seg_u16).tolist()).issubset({0, 1, UNLABELED_U16})

    telemetry = json.loads((out_dir / "telemetry.json").read_text(encoding="utf-8"))
    parts = telemetry["tracks"][track["name"]]["parts"]
    assert len(parts) == 2
    assert abs(parts[0]["dominant_cycles"] - 3.0) < 0.01
    assert abs(parts[1]["dominant_cycles"] - 5.0) < 0.01
    assert abs(parts[0]["peak_displacement"] - 0.1) < 5e-3
    assert abs(parts[1]["peak_displacement"] - 0.05) < 5e-3


def test_read_gaussian_ply(tmp_path: Path):
    p = tmp_path / "test.ply"
    _write_synthetic_ply(p, n=32)
    data = read_gaussian_ply(p)
    assert data["xyz"].shape == (32, 3)
    assert data["rgb"].min() >= 0.0 and data["rgb"].max() <= 1.0
    assert data["opacity"].min() >= 0.0 and data["opacity"].max() <= 1.0
