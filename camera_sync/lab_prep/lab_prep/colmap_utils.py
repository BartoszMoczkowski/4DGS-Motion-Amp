"""COLMAP calibration helpers and generalized RTCP offsets.json generation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .io_utils import read_cameras_binary, read_images_binary, read_points3D_binary


def find_colmap_executable(override: str | None = None) -> str:
    if override and Path(override).is_file():
        return str(Path(override).resolve())
    # Walk up from this module to find repo_root/colmap/COLMAP.bat
    cur = Path(__file__).resolve()
    for parent in [cur.parent] + list(cur.parents):
        cand = parent / "colmap" / "COLMAP.bat"
        if cand.is_file():
            return str(cand)
    found = shutil.which("colmap")
    if found:
        return found
    raise FileNotFoundError(
        "COLMAP executable not found. Provide --colmap-bat or ensure colmap/COLMAP.bat exists."
    )


def _clahe_bgr(img: np.ndarray) -> np.ndarray:
    """Enhance local contrast in LAB L-channel for robust cross-exposure SIFT matching."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)


def _cam_to_colmap_name(cam: str) -> str:
    digits = "".join(filter(str.isdigit, cam))
    return f"image{int(digits)}.jpg" if digits else f"{cam}.jpg"


def run_colmap_sfm(
    ref_images: dict[str, np.ndarray],
    work_dir: str | Path,
    colmap_exe: str,
    camera_model: str = "SIMPLE_RADIAL",
    camera_params: list[float] | None = None,
    use_clahe: bool = True,
    refine_intrinsics: bool = True,
) -> dict[str, Any]:
    """Run COLMAP feature_extractor -> exhaustive_matcher -> mapper on reference frames."""
    work_path = Path(work_dir)
    shutil.rmtree(work_path, ignore_errors=True)
    images_dir = work_path / "images"
    sparse_dir = work_path / "sparse"
    images_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_path / "database.db"

    for cam in sorted(ref_images.keys()):
        im = _clahe_bgr(ref_images[cam]) if use_clahe else ref_images[cam]
        cv2.imwrite(str(images_dir / _cam_to_colmap_name(cam)), im, [int(cv2.IMWRITE_JPEG_QUALITY), 96])

    cmd_ext = [
        colmap_exe,
        "feature_extractor",
        "--database_path",
        str(db_path),
        "--image_path",
        str(images_dir),
        "--ImageReader.single_camera",
        "1",
        "--ImageReader.camera_model",
        camera_model,
        "--FeatureExtraction.max_image_size",
        "4096",
        "--SiftExtraction.max_num_features",
        "16384",
        "--SiftExtraction.estimate_affine_shape",
        "1",
        "--SiftExtraction.domain_size_pooling",
        "1",
    ]
    if camera_params:
        cmd_ext += ["--ImageReader.camera_params", ",".join(f"{v:.6f}" for v in camera_params)]
    subprocess.run(cmd_ext, check=True)

    cmd_match = [
        colmap_exe,
        "exhaustive_matcher",
        "--database_path",
        str(db_path),
        "--FeatureMatching.guided_matching",
        "1",
    ]
    subprocess.run(cmd_match, check=True)

    cmd_map = [
        colmap_exe,
        "mapper",
        "--database_path",
        str(db_path),
        "--image_path",
        str(images_dir),
        "--output_path",
        str(sparse_dir),
        "--Mapper.init_min_tri_angle",
        "4",
        "--Mapper.abs_pose_min_num_inliers",
        "12",
        "--Mapper.abs_pose_min_inlier_ratio",
        "0.15",
    ]
    if not refine_intrinsics:
        cmd_map += [
            "--Mapper.ba_refine_focal_length",
            "0",
            "--Mapper.ba_refine_principal_point",
            "0",
            "--Mapper.ba_refine_extra_params",
            "0",
        ]
    subprocess.run(cmd_map, check=True)

    # Pick the largest registered model if COLMAP emitted multiple sub-models
    submodels = sorted([d for d in sparse_dir.iterdir() if d.is_dir() and (d / "images.bin").is_file()])
    if not submodels:
        raise RuntimeError(f"COLMAP mapper failed to produce any sparse model in {sparse_dir}")

    best_model = max(submodels, key=lambda d: len(read_images_binary(d / "images.bin")))
    imgs = read_images_binary(best_model / "images.bin")
    pts = read_points3D_binary(best_model / "points3D.bin")
    cams = read_cameras_binary(best_model / "cameras.bin")
    mean_err = float(np.mean([p["error"] for p in pts.values()])) if pts else float("nan")

    return {
        "model_dir": best_model,
        "registered_images": len(imgs),
        "expected_images": len(ref_images),
        "num_points3d": len(pts),
        "mean_reproj_error_px": round(mean_err, 4),
        "cameras": cams,
    }


def compute_offsets_from_manifests(
    scene_name: str,
    sync_manifest_path: Path,
    recording_manifest_path: Path | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
    kept_cameras: list[str] | None = None,
    default_shutter_s: float = 0.010,
) -> dict[str, Any]:
    """Generate 4DGS-compatible offsets.json from sync_manifest.json (with optional window trim)."""
    with open(sync_manifest_path, "r", encoding="utf-8") as f:
        sync_manifest = json.load(f)

    all_instants = sync_manifest["instants"]
    if end_idx is None:
        end_idx = len(all_instants) - 1
    instants = all_instants[start_idx : end_idx + 1]
    n_frames = len(instants)
    ref_cam = sync_manifest.get("reference_camera", "cam01")
    measured_fps = float(sync_manifest["fps"])

    all_cams = sorted(list(instants[0]["frames"].keys()))
    camera_ids = [c for c in all_cams if (kept_cameras is None or c in kept_cameras)]
    if ref_cam not in camera_ids and camera_ids:
        ref_cam = camera_ids[0]

    t0 = instants[0]["ntp_unix"]
    t_end = instants[-1]["ntp_unix"]
    duration_s = float(t_end - t0)
    times_rel = np.array([inst["ntp_unix"] - t0 for inst in instants], dtype=np.float64)

    half = max(1, n_frames // 2)
    instants_r1 = instants[:half]
    instants_r2 = instants[half:]

    camera_data: dict[str, Any] = {}
    offsets_s_map: dict[str, float] = {}
    mean_offsets_s_map: dict[str, float] = {}
    drift_map: dict[str, float] = {}

    for cid in camera_ids:
        residuals_ms = np.array([inst["frames"][cid]["residual_ms"] for inst in instants], dtype=np.float64)
        mean_res_ms = float(np.mean(residuals_ms))
        std_res_ms = float(np.std(residuals_ms))
        min_res_ms = float(np.min(residuals_ms))
        max_res_ms = float(np.max(residuals_ms))

        if duration_s > 0 and n_frames >= 2:
            poly = np.polyfit(times_rel, residuals_ms, 1)
            drift_ms_per_s = float(poly[0])
            offset_ms_t0 = float(poly[1])
        else:
            drift_ms_per_s = 0.0
            offset_ms_t0 = mean_res_ms

        drift_s_per_s = drift_ms_per_s / 1000.0
        offset_s_t0 = offset_ms_t0 / 1000.0
        mean_offset_s = mean_res_ms / 1000.0

        if cid == ref_cam:
            offset_s_t0 = offset_ms_t0 = mean_offset_s = mean_res_ms = 0.0
            drift_s_per_s = drift_ms_per_s = std_res_ms = min_res_ms = max_res_ms = 0.0

        r1_mean_ms = float(np.mean([inst["frames"][cid]["residual_ms"] for inst in instants_r1]))
        r2_mean_ms = float(np.mean([inst["frames"][cid]["residual_ms"] for inst in instants_r2]))

        camera_data[cid] = {
            "offset_s": offset_s_t0,
            "offset_ms": offset_ms_t0,
            "mean_offset_s": mean_offset_s,
            "mean_offset_ms": mean_res_ms,
            "drift_s_per_s": drift_s_per_s,
            "drift_ms_per_s": drift_ms_per_s,
            "requires_affine": abs(drift_ms_per_s) >= 0.10,
            "exposure_s": default_shutter_s,
            "residual_stats": {
                "mean_ms": mean_res_ms,
                "std_ms": std_res_ms,
                "min_ms": min_res_ms,
                "max_ms": max_res_ms,
            },
            "split_reproducibility": {
                "range1_mean_ms": r1_mean_ms,
                "range2_mean_ms": r2_mean_ms,
                "diff_ms": abs(r2_mean_ms - r1_mean_ms),
            },
        }
        offsets_s_map[cid] = offset_s_t0
        mean_offsets_s_map[cid] = mean_offset_s
        drift_map[cid] = drift_s_per_s

    return {
        "scene": scene_name,
        "fps": measured_fps,
        "frame_count": n_frames,
        "duration_s": duration_s,
        "reference_camera": ref_cam,
        "exposure_s": default_shutter_s,
        "mid_exposure_corrected": True,
        "offsets_s": offsets_s_map,
        "mean_offsets_s": mean_offsets_s_map,
        "drift_s_per_s": drift_map,
        "cameras": camera_data,
        "provenance": {
            "method": "lab_prep_rtcp_reconstruction",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_sync_manifest": str(sync_manifest_path),
            "source_recording_manifest": str(recording_manifest_path) if recording_manifest_path else None,
            "window_start_idx": int(start_idx),
            "window_end_idx": int(end_idx),
            "instants_total_captured": int(sync_manifest.get("instants_total", len(all_instants))),
            "instants_kept_synced": int(sync_manifest.get("instants_kept", len(all_instants))),
            "frames_exported": n_frames,
        },
    }
