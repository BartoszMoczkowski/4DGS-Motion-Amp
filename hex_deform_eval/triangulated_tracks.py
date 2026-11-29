"""Build and validate multi-view triangulated tracks from 2D observations only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import DATA_ROOT, RUNS_ROOT
from .evaluate import compute_recovery, load_metadata
from .known_motion_oracle import camera_mask, make_scene
from .trajectory_supervision import MID_EXPOSURE_S, corrected_time, project_differentiable


def triangulate_dlt(points_2d: np.ndarray, projection_matrices: np.ndarray, valid: np.ndarray, image_sizes: np.ndarray) -> np.ndarray:
    if len(points_2d) != len(projection_matrices) or len(points_2d) != len(valid):
        raise ValueError("Triangulation inputs have inconsistent lengths")
    rows = []
    for point, projection, is_valid, image_size in zip(points_2d, projection_matrices, valid, image_sizes):
        if not is_valid:
            continue
        normalized = point / image_size * 2.0 - 1.0
        rows.append(normalized[0] * projection[2] - projection[0])
        rows.append(normalized[1] * projection[2] - projection[1])
    if len(rows) < 4:
        raise ValueError("At least two valid views are required")
    _, _, vh = np.linalg.svd(np.asarray(rows), full_matrices=False)
    homogeneous = vh[-1]
    if abs(homogeneous[3]) < 1e-12:
        raise ValueError("Degenerate triangulation")
    return homogeneous[:3] / homogeneous[3]


def refine_triangulation(points_2d, projection_matrices, valid, image_sizes, initial):
    from scipy.optimize import least_squares

    indices = np.flatnonzero(valid)
    projections = projection_matrices[indices]
    sizes = image_sizes[indices]
    observations = points_2d[indices]

    def residuals(xyz):
        homogeneous = np.r_[xyz, 1.0]
        clips = projections @ homogeneous
        uv = (clips[:, :2] / clips[:, 3:4] * 0.5 + 0.5) * sizes
        return (uv - observations).reshape(-1)

    result = least_squares(
        residuals,
        initial,
        loss="soft_l1",
        f_scale=0.05,
        max_nfev=50,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    return result.x


def triangulate_robust(points_2d: np.ndarray, projection_matrices: np.ndarray, valid: np.ndarray, image_sizes: np.ndarray) -> np.ndarray:
    active = valid.copy()
    estimate = None
    for _ in range(4):
        estimate = triangulate_dlt(points_2d, projection_matrices, active, image_sizes)
        residuals = np.full(len(points_2d), np.inf)
        for index, (projection, is_valid, image_size) in enumerate(
            zip(projection_matrices, active, image_sizes)
        ):
            if not is_valid:
                continue
            clip = projection @ np.r_[estimate, 1.0]
            uv = (clip[:2] / clip[3] * 0.5 + 0.5) * image_size
            residuals[index] = np.linalg.norm(uv - points_2d[index])
        if np.nanmax(residuals) < 0.5:
            return refine_triangulation(points_2d, projection_matrices, valid, image_sizes, estimate)
        active[int(np.nanargmax(residuals))] = False
        if active.sum() < 2:
            break
    return refine_triangulation(points_2d, projection_matrices, valid, image_sizes, estimate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=DATA_ROOT / "w11_s1_v4_full164")
    parser.add_argument("--out", type=Path, default=RUNS_ROOT / "triangulated_tracks")
    parser.add_argument("--tracks-per-population", type=int, default=128)
    parser.add_argument("--housing-tracks", type=int)
    parser.add_argument("--static-tracks", type=int)
    args = parser.parse_args()
    housing_track_count = args.housing_tracks or args.tracks_per_population
    static_track_count = args.static_tracks or args.tracks_per_population
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    motion, offsets, scale = load_metadata(args.scene)
    segmentation = np.load(args.scene / "gt_segmentation.npz")
    initial = segmentation["points"].astype(np.float64)
    labels = segmentation["labels"] == 1
    rng = np.random.default_rng(42)
    housing_indices = rng.choice(np.flatnonzero(labels), size=housing_track_count, replace=False)
    static_indices = rng.choice(np.flatnonzero(~labels), size=static_track_count, replace=False)
    selected = np.concatenate([housing_indices, static_indices])
    canonical = initial[selected]
    is_housing = np.concatenate([
        np.ones(len(housing_indices), dtype=bool),
        np.zeros(len(static_indices), dtype=bool),
    ])
    scene, _, _, _ = make_scene(
        RUNS_ROOT / "C2_full164_best30k/resolved_config.yaml",
        args.scene,
        RUNS_ROOT / "C2_full164_best30k/train_out",
        30000,
    )
    fps = float(offsets["fps"])
    frames = int(motion["frame_count"])
    camera_groups = {f"cam{index:02d}": [] for index in range(1, 11)}
    for index in range(len(scene.getTrainCameras())):
        camera = scene.getTrainCameras()[index]
        camera_groups[camera.cam_name].append(camera)
        camera.original_image = torch.empty(0)

    source_uv = np.zeros((10, frames, len(selected), 2), dtype=np.float64)
    valid = np.zeros((10, frames, len(selected)), dtype=bool)
    projection_matrices = []
    gt_xyz = np.zeros((frames, len(selected), 3), dtype=np.float64)
    axis = np.asarray(motion["axis"], dtype=np.float64)
    for frame in range(frames):
        physical_time = frame / fps + MID_EXPOSURE_S
        displacement = (
            float(motion["amplitude_3d_m"])
            * scale
            * np.sin(2 * np.pi * float(motion["frequency_hz"]) * physical_time)
            * axis
        )
        gt_xyz[frame] = canonical + displacement[None, :] * is_housing[:, None]

    for camera_index, (name, cameras) in enumerate(camera_groups.items()):
        cameras.sort(key=lambda camera: camera.frame_idx)
        projection_matrices.append(cameras[0].full_proj_transform.detach().cpu().numpy().T)
        for camera in cameras:
            frame = int(camera.frame_idx)
            uv = project_differentiable(
                torch.as_tensor(gt_xyz[frame], dtype=torch.float32, device="cuda"), camera
            ).cpu().numpy()
            source_uv[camera_index, frame] = uv
            mask = camera_mask(args.scene, camera).cpu().numpy()
            depth = camera.full_proj_transform.detach().cpu().numpy() @ np.concatenate([
                gt_xyz[frame], np.ones((len(selected), 1))
            ], axis=1).T
            in_frame = (
                (uv[:, 0] >= 0)
                & (uv[:, 0] < camera.image_width)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < camera.image_height)
            )
            pixel_x = np.clip(np.rint(uv[:, 0]).astype(int), 0, camera.image_width - 1)
            pixel_y = np.clip(np.rint(uv[:, 1]).astype(int), 0, camera.image_height - 1)
            on_housing = mask[pixel_y, pixel_x]
            valid[camera_index, frame] = (
                in_frame
                & (depth[3] > 1.0)
                & (on_housing | ~is_housing)
            )

    coverage = valid.sum(axis=(0, 1))
    keep = []
    for population in (True, False):
        candidates = np.flatnonzero(is_housing == population)
        ranked = candidates[np.argsort(-coverage[candidates])]
        count = housing_track_count if population else static_track_count
        keep.extend(ranked[: min(count, len(ranked))])
    keep = np.asarray(keep, dtype=int)
    selected = selected[keep]
    canonical = canonical[keep]
    is_housing = is_housing[keep]
    source_uv = source_uv[:, :, keep, :]
    valid = valid[:, :, keep]
    gt_xyz = gt_xyz[:, keep, :]

    triangulated = np.full_like(gt_xyz, np.nan)
    reprojection_errors = np.zeros((10, frames, len(selected)))
    for frame in range(frames):
        for point_index in range(len(selected)):
            observations = source_uv[:, frame, point_index]
            valid_views = valid[:, frame, point_index]
            if valid_views.sum() < 2:
                continue
            try:
                triangulated[frame, point_index] = triangulate_robust(
                    observations,
                    np.asarray(projection_matrices),
                    valid_views,
                    np.tile(
                        np.array([cameras[0].image_width, cameras[0].image_height], dtype=np.float64),
                        (10, 1),
                    ),
                )
            except ValueError:
                continue
            for camera_index in range(10):
                if not valid_views[camera_index]:
                    continue
                camera = camera_groups[f"cam{camera_index + 1:02d}"][frame]
                projected = project_differentiable(
                    torch.as_tensor(triangulated[frame, point_index:point_index + 1], dtype=torch.float32, device="cuda"),
                    camera,
                )[0].cpu().numpy()
                reprojection_errors[camera_index, frame, point_index] = np.linalg.norm(
                    projected - observations[camera_index]
                )

    complete_tracks = np.isfinite(triangulated[:, :, 0]).mean(axis=0) >= 0.90
    if complete_tracks.sum() < 4 or not complete_tracks[is_housing].any() or not complete_tracks[~is_housing].any():
        raise ValueError("Insufficient housing/static tracks with at least 90% temporal coverage")
    interpolated = ~np.isfinite(triangulated)
    raw_valid_fraction = float(np.isfinite(triangulated[:, :, 0]).mean())
    frame_indices = np.arange(frames)
    for point_index in np.flatnonzero(complete_tracks):
        observed = np.isfinite(triangulated[:, point_index, 0])
        for dimension in range(3):
            values = triangulated[observed, point_index, dimension]
            triangulated[~observed, point_index, dimension] = np.interp(
                frame_indices[~observed], frame_indices[observed], values
            )
    reference_times = np.arange(frames) / fps + MID_EXPOSURE_S
    metrics = compute_recovery(
        triangulated[:, complete_tracks, :].transpose(1, 0, 2),
        reference_times,
        {"housing": is_housing[complete_tracks], "static": ~is_housing[complete_tracks]},
        motion,
        scale,
    )
    errors = np.linalg.norm(triangulated[:, complete_tracks, :] - gt_xyz[:, complete_tracks, :], axis=2)
    finite_errors = errors[np.isfinite(errors)]
    metrics["triangulation"] = {
        "median_error_mm": float(np.median(finite_errors) / scale * 1000),
        "p90_error_mm": float(np.quantile(finite_errors, 0.9) / scale * 1000),
        "max_error_mm": float(finite_errors.max() / scale * 1000),
        "median_reprojection_error_px": float(np.median(reprojection_errors[valid])),
        "valid_track_fraction": raw_valid_fraction,
        "interpolated_cell_fraction": float(interpolated.mean()),
        "complete_tracks": int(complete_tracks.sum()),
        "complete_housing": int(complete_tracks[is_housing].sum()),
        "complete_static": int(complete_tracks[~is_housing].sum()),
    }
    metrics["measurement_pass"] = bool(
        0.9 <= metrics["amplitude_ratio"] <= 1.1
        and metrics["absolute_phase_error_deg"] < 5.0
        and metrics["triangulation"]["median_error_mm"] < 0.05
        and metrics["direction_cosine"] >= 0.95
        and metrics["triangulation"]["complete_housing"] >= 16
        and metrics["triangulation"]["complete_static"] >= 16
    )
    np.savez_compressed(
        args.out / "tracks.npz",
        selected_indices=selected,
        initial_xyz=canonical,
        is_housing=is_housing,
        complete_tracks=complete_tracks,
        interpolated=interpolated,
        source_uv=source_uv,
        valid=valid,
        projection_matrices=np.asarray(projection_matrices),
        triangulated_xyz=triangulated,
        gt_xyz=gt_xyz,
        reference_times=reference_times,
        reprojection_errors=reprojection_errors,
    )
    (args.out / "result.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(
        "# Multi-view triangulation measurement gate\n\n"
        f"- Amplitude ratio: {metrics['amplitude_ratio']:.5f}\n"
        f"- Phase error: {metrics['absolute_phase_error_deg']:.4f} deg\n"
        f"- Direction cosine: {metrics['direction_cosine']:.5f}\n"
        f"- Median 3D error: {metrics['triangulation']['median_error_mm']:.6f} mm\n"
        f"- Median reprojection error: {metrics['triangulation']['median_reprojection_error_px']:.6f} px\n"
        f"- Valid track fraction: {metrics['triangulation']['valid_track_fraction']:.4f}\n"
        f"- Verdict: {'PASS' if metrics['measurement_pass'] else 'FAIL'}\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
