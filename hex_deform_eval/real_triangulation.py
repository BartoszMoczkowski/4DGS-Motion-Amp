"""Triangulate quality-gated real optical tracks and test observability."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import RUNS_ROOT
from .evaluate import _phasor_fit
from .triangulated_tracks import triangulate_robust


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-coverage", type=float, default=0.9)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    data = np.load(args.tracks)
    source_uv = data["tracks"]
    quality = data["quality"]
    selected_indices = data["selected_indices"]
    initial_xyz = data["selected_xyz"]
    is_housing = data["is_housing"]
    projection_matrices = data["projection_matrices"]
    image_sizes = data["image_sizes"]
    times = data["times"]
    frames = source_uv.shape[1]
    n_tracks = len(selected_indices)
    triangulated = np.full((frames, n_tracks, 3), np.nan)
    valid_views_count = np.zeros((frames, n_tracks), dtype=np.int64)
    reprojection_errors = np.zeros(source_uv.shape[:3])

    for frame in range(frames):
        for point_index in range(n_tracks):
            observations = source_uv[:, frame, point_index]
            valid = quality[:, point_index] & np.isfinite(observations).all(axis=1)
            if valid.sum() < 2:
                continue
            try:
                xyz = triangulate_robust(
                    observations,
                    projection_matrices,
                    valid,
                    image_sizes,
                )
            except (ValueError, np.linalg.LinAlgError):
                continue
            triangulated[frame, point_index] = xyz
            valid_views_count[frame, point_index] = int(valid.sum())
            for camera_index in np.flatnonzero(valid):
                clip = projection_matrices[camera_index] @ np.r_[xyz, 1.0]
                uv = (clip[:2] / clip[3] * 0.5 + 0.5) * image_sizes[camera_index]
                reprojection_errors[camera_index, frame, point_index] = np.linalg.norm(
                    uv - observations[camera_index]
                )

    coverage = np.isfinite(triangulated[:, :, 0]).mean(axis=0)
    complete_tracks = coverage >= args.min_coverage
    complete_housing = int(complete_tracks[is_housing].sum())
    complete_static = int(complete_tracks[~is_housing].sum())
    if complete_housing < 16 or complete_static < 16:
        result = {
            "measurement_pass": False,
            "reason": "insufficient_complete_tracks",
            "complete_housing": complete_housing,
            "complete_static": complete_static,
            "raw_valid_housing": int((coverage[is_housing] >= args.min_coverage).sum()),
            "raw_valid_static": int((coverage[~is_housing] >= args.min_coverage).sum()),
        }
        (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
        return

    frame_indices = np.arange(frames)
    for point_index in np.flatnonzero(complete_tracks):
        observed = np.isfinite(triangulated[:, point_index, 0])
        for dimension in range(3):
            values = triangulated[observed, point_index, dimension]
            triangulated[~observed, point_index, dimension] = np.interp(
                frame_indices[~observed], frame_indices[observed], values
            )

    reference_times = times[0]
    fit = _phasor_fit(triangulated.transpose(1, 0, 2), reference_times, 5.690745121784875)
    mean_cos = fit["cos"][complete_tracks].mean(axis=0)
    mean_sin = fit["sin"][complete_tracks].mean(axis=0)
    housing_fit = _phasor_fit(
        triangulated[:, complete_tracks & is_housing, :].transpose(1, 0, 2),
        reference_times,
        5.690745121784875,
    )
    static_fit = _phasor_fit(
        triangulated[:, complete_tracks & ~is_housing, :].transpose(1, 0, 2),
        reference_times,
        5.690745121784875,
    )
    housing_phasor = np.sqrt(np.sum(housing_fit["cos"].mean(axis=0)**2 + housing_fit["sin"].mean(axis=0)**2))
    static_phasor = np.sqrt(np.sum(static_fit["cos"].mean(axis=0)**2 + static_fit["sin"].mean(axis=0)**2))
    static_leakage = static_phasor / (housing_phasor + 1e-12)
    valid_errors = reprojection_errors[reprojection_errors > 0]
    median_reprojection = float(np.median(valid_errors)) if len(valid_errors) else float("inf")
    measurement_pass = bool(
        median_reprojection < 0.5
        and static_leakage < 0.1
        and complete_housing >= 16
        and complete_static >= 16
    )
    result = {
        "measurement_pass": measurement_pass,
        "complete_housing": complete_housing,
        "complete_static": complete_static,
        "median_reprojection_error_px": median_reprojection,
        "housing_phasor_scene_units": float(housing_phasor),
        "static_phasor_scene_units": float(static_phasor),
        "static_leakage_ratio": float(static_leakage),
    }
    np.savez_compressed(
        args.out / "tracks.npz",
        selected_indices=selected_indices,
        initial_xyz=initial_xyz,
        is_housing=is_housing,
        complete_tracks=complete_tracks,
        triangulated_xyz=triangulated,
        reference_times=reference_times,
        source_uv=source_uv,
        valid=quality,
        projection_matrices=projection_matrices,
        image_sizes=image_sizes,
        reprojection_errors=reprojection_errors,
    )
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
