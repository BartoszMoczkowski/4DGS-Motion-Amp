"""Build quality-gated real optical tracks from projected canonical landmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from . import REPO_ROOT, RUNS_ROOT
from .known_motion_oracle import make_scene
from .trajectory_supervision import project_differentiable

SCENE = REPO_ROOT / "data/multipleview/turbine_r1_missing_6"
BASELINE = REPO_ROOT / "runs/turbine_r1_missing_6_w1_e1a-5c67daa2"
FREQUENCY_HZ = 5.690745121784875


def harmonic_fit(signal: np.ndarray, times: np.ndarray) -> tuple[float, float]:
    design = np.stack([
        np.ones_like(times),
        np.cos(2 * np.pi * FREQUENCY_HZ * times),
        np.sin(2 * np.pi * FREQUENCY_HZ * times),
    ], axis=1)
    coefficients = np.linalg.lstsq(design, signal, rcond=None)[0]
    residual = signal - design @ coefficients
    r2 = 1.0 - np.sum(residual**2) / (np.sum((signal - signal.mean())**2) + 1e-12)
    return float(np.hypot(coefficients[1], coefficients[2])), float(r2)


def track_patch(image, template, x, y, patch_radius=16, search_radius=8):
    x0 = int(round(x)) - search_radius - patch_radius
    y0 = int(round(y)) - search_radius - patch_radius
    size = 2 * (patch_radius + search_radius) + 1
    roi = image[y0:y0 + size, x0:x0 + size]
    result = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, location = cv2.minMaxLoc(result)
    mx, my = location
    dx = dy = 0.0
    if 1 <= mx < result.shape[1] - 1 and 1 <= my < result.shape[0] - 1:
        denominator_x = 2 * (2 * result[my, mx] - result[my, mx + 1] - result[my, mx - 1])
        denominator_y = 2 * (2 * result[my + 1, mx] - result[my - 1, mx] - result[my, mx])
        if abs(denominator_x) > 1e-6:
            dx = float(np.clip((result[my, mx + 1] - result[my, mx - 1]) / denominator_x, -1, 1))
        if abs(denominator_y) > 1e-6:
            dy = float(np.clip((result[my + 1, mx] - result[my, mx - 1]) / denominator_y, -1, 1))
    return (
        x - search_radius + mx + dx,
        y - search_radius + my + dy,
        float(peak),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RUNS_ROOT / "real_optical_tracks")
    parser.add_argument("--max-housing", type=int, default=400)
    parser.add_argument("--max-static", type=int, default=200)
    parser.add_argument("--patch-radius", type=int, default=16)
    parser.add_argument("--search-radius", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    scene, gaussians, _, _ = make_scene(
        BASELINE / "train_default_arguments_bridge.py",
        SCENE,
        BASELINE / "train_out",
        15000,
    )
    from scene.roi_grid import load_roi_grid, voxel_roi_mask

    roi = load_roi_grid(SCENE / "roi_voxels.npz", device="cuda")
    housing = voxel_roi_mask(gaussians.get_xyz, roi).detach().cpu().numpy()
    opacity = gaussians.get_opacity.detach().cpu().numpy().reshape(-1)
    xyz = gaussians.get_xyz.detach().cpu().numpy()
    camera_groups = {f"cam{index:02d}": [] for index in range(1, 11)}
    for index in range(len(scene.getTrainCameras())):
        camera = scene.getTrainCameras()[index]
        camera_groups[camera.cam_name].append(camera)
        camera.original_image = torch.empty(0)

    first_cameras = []
    visible = np.zeros((10, len(xyz)), dtype=bool)
    initial_uv = np.zeros((10, len(xyz), 2), dtype=np.float64)
    for camera_index, (name, cameras) in enumerate(camera_groups.items()):
        cameras.sort(key=lambda camera: camera.frame_idx)
        camera = cameras[0]
        first_cameras.append(camera)
        uv = project_differentiable(torch.as_tensor(xyz, dtype=torch.float32, device="cuda"), camera).cpu().numpy()
        initial_uv[camera_index] = uv
        in_frame = (
            (uv[:, 0] >= args.patch_radius + args.search_radius + 1)
            & (uv[:, 0] < camera.image_width - args.patch_radius - args.search_radius - 1)
            & (uv[:, 1] >= args.patch_radius + args.search_radius + 1)
            & (uv[:, 1] < camera.image_height - args.patch_radius - args.search_radius - 1)
        )
        px = np.clip(np.rint(uv[:, 0]).astype(int), 0, camera.image_width - 1)
        py = np.clip(np.rint(uv[:, 1]).astype(int), 0, camera.image_height - 1)
        visible[camera_index] = in_frame & (opacity > 0.1)

    candidates = []
    candidate_housing = []
    rng = np.random.default_rng(42)
    for label, maximum in ((True, args.max_housing), (False, args.max_static)):
        eligible = np.flatnonzero((housing == label) & (visible.sum(axis=0) >= 4))
        if len(eligible) > maximum:
            eligible = np.sort(rng.choice(eligible, size=maximum, replace=False))
        candidates.extend(eligible.tolist())
        candidate_housing.extend([label] * len(eligible))
    selected = np.asarray(candidates, dtype=int)
    candidate_housing = np.asarray(candidate_housing, dtype=bool)
    visible = visible[:, selected]
    initial_uv = initial_uv[:, selected, :]
    selected_xyz = xyz[selected]
    n_tracks = len(selected)
    if n_tracks == 0:
        raise RuntimeError("No candidate landmarks passed visibility selection")

    for camera_index, camera in enumerate(first_cameras):
        source = Image.open(SCENE / camera.cam_name / "frame_00001.jpg").convert("RGB")
        draw = ImageDraw.Draw(source)
        for point_index in np.flatnonzero(visible[camera_index]):
            x, y = initial_uv[camera_index, point_index]
            color = (255, 0, 0) if candidate_housing[point_index] else (0, 255, 0)
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=color, width=2)
        destination = args.out / "previews"
        destination.mkdir(parents=True, exist_ok=True)
        source.resize((1600, 900)).save(destination / f"{camera.cam_name}_landmarks.jpg")

    frame_counts = [len(camera_groups[f"cam{index:02d}"]) for index in range(1, 11)]
    if len(set(frame_counts)) != 1:
        raise ValueError(f"Camera frame counts differ: {frame_counts}")
    frames = frame_counts[0]
    tracks = np.full((10, frames, n_tracks, 2), np.nan, dtype=np.float64)
    correlations = np.zeros((10, frames, n_tracks), dtype=np.float64)
    times = np.zeros((10, frames), dtype=np.float64)

    for camera_index, (name, cameras) in enumerate(camera_groups.items()):
        active_indices = np.flatnonzero(visible[camera_index])
        first_image = cv2.imread(str(SCENE / name / "frame_00001.jpg"), cv2.IMREAD_GRAYSCALE)
        templates = []
        coordinates = []
        kept_indices = []
        radius = args.patch_radius
        for point_index in active_indices:
            x, y = initial_uv[camera_index, point_index]
            ix, iy = int(round(x)), int(round(y))
            template = first_image[iy - radius:iy + radius + 1, ix - radius:ix + radius + 1]
            if template.shape != (2 * radius + 1, 2 * radius + 1):
                continue
            if float(template.std()) < 5.0:
                continue
            templates.append(template)
            coordinates.append((x, y))
            kept_indices.append(point_index)
        print(f"{name}: tracking {len(templates)} patches", flush=True)
        for frame, camera in enumerate(cameras):
            image = first_image if frame == 0 else cv2.imread(
                str(SCENE / name / f"frame_{frame + 1:05d}.jpg"), cv2.IMREAD_GRAYSCALE
            )
            times[camera_index, frame] = float(camera.physical_time)
            for point_index, template, (x, y) in zip(kept_indices, templates, coordinates):
                tx, ty, response = track_patch(
                    image, template, x, y, args.patch_radius, args.search_radius
                )
                tracks[camera_index, frame, point_index] = (tx, ty)
                correlations[camera_index, frame, point_index] = response
        print(f"{name}: complete", flush=True)

    quality = np.zeros((10, n_tracks), dtype=bool)
    amplitudes = np.zeros((10, n_tracks))
    r2_scores = np.zeros((10, n_tracks))
    median_correlations = np.zeros((10, n_tracks))
    for camera_index in range(10):
        for point_index in range(n_tracks):
            uv = tracks[camera_index, :, point_index, :]
            if not np.isfinite(uv).all():
                continue
            displacement = uv - uv[0]
            frame_indices = np.arange(frames)
            detrended = displacement.copy()
            for dimension in range(2):
                polynomial = np.polyfit(frame_indices, displacement[:, dimension], 1)
                detrended[:, dimension] -= np.polyval(polynomial, frame_indices)
            if np.linalg.norm(detrended, axis=1).max() > 15.0:
                continue
            covariance = np.cov(detrended.T)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            principal = eigenvectors[:, -1]
            signal = detrended @ principal
            amplitude, r2 = harmonic_fit(signal, times[camera_index])
            correlation = float(np.median(correlations[camera_index, :, point_index]))
            amplitudes[camera_index, point_index] = amplitude
            r2_scores[camera_index, point_index] = r2
            median_correlations[camera_index, point_index] = correlation
            quality[camera_index, point_index] = bool(
                r2 >= 0.5 and amplitude >= 0.05 and correlation >= 0.5
            )

    np.savez_compressed(
        args.out / "raw_tracks.npz",
        selected_indices=selected,
        selected_xyz=selected_xyz,
        is_housing=candidate_housing,
        tracks=tracks,
        correlations=correlations,
        times=times,
        visible=visible,
        initial_uv=initial_uv,
        quality=quality,
        amplitudes=amplitudes,
        r2_scores=r2_scores,
        median_correlations=median_correlations,
        projection_matrices=np.asarray([
            camera.full_proj_transform.detach().cpu().numpy().T for camera in first_cameras
        ]),
        image_sizes=np.asarray([[camera.image_width, camera.image_height] for camera in first_cameras]),
    )
    report = {
        "tracks": n_tracks,
        "housing_tracks": int(candidate_housing.sum()),
        "static_tracks": int(candidate_housing.size - candidate_housing.sum()),
        "frames": frames,
        "per_camera": {},
    }
    for camera_index, camera in enumerate(first_cameras):
        valid = quality[camera_index]
        report["per_camera"][camera.cam_name] = {
            "valid": int(valid.sum()),
            "valid_housing": int((valid & candidate_housing).sum()),
            "valid_static": int((valid & ~candidate_housing).sum()),
            "median_r2": float(np.median(r2_scores[camera_index, visible[camera_index]])) if visible[camera_index].any() else None,
            "median_amplitude_px": float(np.median(amplitudes[camera_index, visible[camera_index]])) if visible[camera_index].any() else None,
        }
    report["valid_housing_landmarks"] = int((quality[:, candidate_housing].sum(axis=0) >= 2).sum())
    report["valid_static_landmarks"] = int((quality[:, ~candidate_housing].sum(axis=0) >= 2).sum())
    report["optical_gate_pass"] = bool(report["valid_housing_landmarks"] >= 16)
    (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(
        "# Real optical track gate\n\n"
        + "\n".join(
            f"- {camera}: {metrics['valid']} valid ({metrics['valid_housing']} housing, {metrics['valid_static']} static)"
            for camera, metrics in report["per_camera"].items()
        )
        + f"\n\nValid housing landmarks in >=2 views: {report['valid_housing_landmarks']}\n"
        + f"Verdict: {'PASS' if report['optical_gate_pass'] else 'FAIL'}\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
