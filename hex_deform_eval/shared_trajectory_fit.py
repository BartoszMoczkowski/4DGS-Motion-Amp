"""Fit one shared fundamental translation phasor from triangulated tracks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import RUNS_ROOT
from .evaluate import compute_recovery, load_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--scene", type=Path, default=Path("hex_deform_eval/data/w11_s1_v4_full164"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    motion, _, scale = load_metadata(args.scene)
    tracks = np.load(args.tracks)
    complete = tracks["complete_tracks"]
    housing = tracks["is_housing"][complete]
    initial = tracks["initial_xyz"][complete]
    triangulated = tracks["triangulated_xyz"][:, complete, :]
    times = tracks["reference_times"]
    displacement = triangulated - initial[None, :, :]
    mean_displacement = displacement[:, housing, :].mean(axis=1)
    f0 = float(motion["frequency_hz"])
    design = np.stack([
        np.ones_like(times),
        np.cos(2 * np.pi * f0 * times),
        np.sin(2 * np.pi * f0 * times),
    ], axis=1)
    coefficients = np.linalg.pinv(design) @ mean_displacement
    phasor_matrix = coefficients[1:].T
    left, singular, _ = np.linalg.svd(phasor_matrix, full_matrices=False)
    axis = left[:, 0]
    axis /= np.linalg.norm(axis)
    cos_coeff, sin_coeff = phasor_matrix.T @ axis
    amplitude = float(np.hypot(cos_coeff, sin_coeff))
    phase = float(np.arctan2(cos_coeff, sin_coeff))
    shared = (
        np.cos(2 * np.pi * f0 * times)[:, None] * (cos_coeff * axis)[None, :]
        + np.sin(2 * np.pi * f0 * times)[:, None] * (sin_coeff * axis)[None, :]
    )
    predicted = np.broadcast_to(initial[None, :, :], (len(times), len(initial), 3)).copy()
    predicted[:, housing, :] += shared[:, None, :]
    metrics = compute_recovery(
        predicted.transpose(1, 0, 2),
        times,
        {"housing": housing, "static": ~housing},
        motion,
        scale,
    )
    centered = mean_displacement - mean_displacement.mean(axis=0, keepdims=True)
    centered_fit = shared - shared.mean(axis=0, keepdims=True)
    metrics["shared_fit_nrmse"] = float(np.linalg.norm(centered - centered_fit) / (np.linalg.norm(centered) + 1e-12))
    metrics["axis"] = axis.tolist()
    metrics["cos_coeff"] = float(cos_coeff)
    metrics["sin_coeff"] = float(sin_coeff)
    metrics["amplitude_scene_units"] = amplitude
    metrics["phase_rad"] = phase
    metrics["singular_values"] = singular.tolist()
    metrics["shared_fit_pass"] = bool(
        metrics["amplitude_ratio"] >= 0.9
        and metrics["amplitude_ratio"] <= 1.1
        and metrics["absolute_phase_error_deg"] < 5.0
        and metrics["direction_cosine"] >= 0.95
        and metrics["shared_fit_nrmse"] < 0.1
    )
    np.savez_compressed(
        args.out / "shared_init.npz",
        axis=axis,
        cos_coeff=cos_coeff,
        sin_coeff=sin_coeff,
        amplitude=amplitude,
        phase=phase,
        frequency_hz=f0,
        pivot=initial[housing].mean(axis=0),
        track_file=str(args.tracks),
    )
    (args.out / "result.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(
        "# Shared trajectory fit\n\n"
        f"- Amplitude ratio: {metrics['amplitude_ratio']:.6f}\n"
        f"- Phase error: {metrics['absolute_phase_error_deg']:.6f} deg\n"
        f"- Direction cosine: {metrics['direction_cosine']:.6f}\n"
        f"- Shared fit NRMSE: {metrics['shared_fit_nrmse']:.6f}\n"
        f"- Verdict: {'PASS' if metrics['shared_fit_pass'] else 'FAIL'}\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
