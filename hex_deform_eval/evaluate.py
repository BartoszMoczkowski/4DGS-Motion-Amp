"""Shared physical-time and recovery metrics for the isolated experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import DATA_ROOT, F0_HZ


def load_metadata(scene: Path) -> tuple[dict[str, Any], dict[str, Any], float]:
    motion = json.loads((scene / "gt_motion_info.json").read_text(encoding="utf-8"))
    offsets = json.loads((scene / "offsets.json").read_text(encoding="utf-8"))
    scale = json.loads((scene / "scene_scale.json").read_text(encoding="utf-8"))["total_scale"]
    return motion, offsets, float(scale)


def camera_times(scene: Path, image_length: int | None = None) -> dict[str, np.ndarray]:
    motion, offsets, _ = load_metadata(scene)
    frames = int(motion["frame_count"])
    length = int(image_length or frames)
    fps = float(offsets["fps"])
    reference = str(offsets.get("reference_camera", "cam01"))
    reference_offset = float(offsets["offsets_s"][reference])
    indices = np.arange(frames, dtype=np.float64)
    physical = []
    normalized = []
    names = []
    for camera_index in range(1, 11):
        name = f"cam{camera_index:02d}"
        delta = float(offsets["offsets_s"][name]) - reference_offset
        drift = float(offsets.get("drift_s_per_s", {}).get(name, 0.0))
        physical.append((1.0 + drift) * indices / fps + delta)
        normalized.append(((1.0 + drift) * indices + delta * fps) / length)
        names.append(name)
    return {
        "names": np.asarray(names),
        "indices": indices,
        "physical": np.stack(physical),
        "normalized": np.stack(normalized),
        "reference_physical": physical[0],
        "reference_normalized": normalized[0],
        "fps": np.asarray(fps),
        "image_length": np.asarray(length),
    }


def population_masks(scene: Path, canonical: np.ndarray, opacity: np.ndarray | None = None) -> dict[str, np.ndarray]:
    labels_path = scene / "gt_segmentation.npz"
    if labels_path.is_file():
        labels = np.load(labels_path)["labels"]
        if len(labels) == len(canonical):
            return {"housing": labels == 1, "static": labels == 0}

    motion, _, scale = load_metadata(scene)
    center = np.asarray(motion["housing_center"], dtype=np.float64) * scale
    bounds = np.asarray(motion["housing_bbox"], dtype=np.float64) * scale
    half = (bounds[1] - bounds[0]) / 2.0
    housing = np.all(np.abs(canonical - center) <= half * 1.05, axis=1)
    shell = np.all(np.abs(canonical - center) <= half * 1.3, axis=1)
    if opacity is not None:
        housing &= opacity > 0.5
        shell &= opacity > 0.1
    return {"housing": housing, "static": ~shell}


def _phasor_fit(traj: np.ndarray, times: np.ndarray, f0: float) -> dict[str, np.ndarray]:
    design = np.stack(
        [np.ones_like(times), np.cos(2 * np.pi * f0 * times), np.sin(2 * np.pi * f0 * times)],
        axis=1,
    )
    coefficients = np.einsum("mtn,tk->mnk", traj, np.linalg.pinv(design).T)
    reconstruction = np.einsum("tk,mnk->mtn", design, coefficients)
    return {
        "constant": coefficients[:, :, 0],
        "cos": coefficients[:, :, 1],
        "sin": coefficients[:, :, 2],
        "residual": traj - reconstruction,
    }


def compute_recovery(
    traj: np.ndarray,
    times_physical: np.ndarray,
    masks: dict[str, np.ndarray],
    motion: dict[str, Any],
    scale: float,
) -> dict[str, Any]:
    trajectory = np.asarray(traj, dtype=np.float64)
    times = np.asarray(times_physical, dtype=np.float64)
    if trajectory.ndim != 3 or trajectory.shape[2] != 3:
        raise ValueError(f"Expected trajectory [N,T,3], got {trajectory.shape}")
    if trajectory.shape[1] != len(times):
        raise ValueError(f"Trajectory has {trajectory.shape[1]} times but received {len(times)}")
    f0 = float(motion.get("frequency_hz", F0_HZ))
    axis = np.asarray(motion["axis"], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    gt_amplitude_mm = float(motion["amplitude_3d_m"]) * 1000.0
    gt_phase = float(motion.get("phase_deg", 0.0))

    fit = _phasor_fit(trajectory, times, f0)
    result: dict[str, Any] = {
        "frequency_hz": f0,
        "population_size": int(len(trajectory)),
        "time_samples": int(len(times)),
        "time_start_s": float(times.min()),
        "time_end_s": float(times.max()),
        "gt_amplitude_mm": gt_amplitude_mm,
        "gt_phase_deg": gt_phase,
    }
    population = {}
    for name in ("housing", "static"):
        mask = np.asarray(masks[name], dtype=bool)
        if not mask.any():
            raise ValueError(f"Empty {name} population")
        cos = fit["cos"][mask]
        sin = fit["sin"][mask]
        mean_cos = cos.mean(axis=0) / scale * 1000.0
        mean_sin = sin.mean(axis=0) / scale * 1000.0
        amplitude_per_point = np.linalg.norm(np.hypot(cos, sin), axis=1) / scale * 1000.0
        noise = fit["residual"][mask].std(axis=1).mean(axis=1)
        snr = np.linalg.norm(np.hypot(cos, sin), axis=1) / (noise * np.sqrt(2) + 1e-12)
        population[name] = {
            "count": int(mask.sum()),
            "mean_cos_mm": mean_cos.tolist(),
            "mean_sin_mm": mean_sin.tolist(),
            "phasor_amplitude_mm": float(np.sqrt(np.sum(mean_cos**2 + mean_sin**2))),
            "median_point_amplitude_mm": float(np.median(amplitude_per_point)),
            "median_point_snr": float(np.median(snr)),
            "point_snr_above_3_fraction": float(np.mean(snr > 3)),
        }

    housing_cos = np.asarray(population["housing"]["mean_cos_mm"])
    housing_sin = np.asarray(population["housing"]["mean_sin_mm"])
    recovered_cos = float(np.dot(housing_cos, axis))
    recovered_sin = float(np.dot(housing_sin, axis))
    recovered_amplitude = float(np.hypot(recovered_cos, recovered_sin))
    recovered_vector = housing_sin + 1j * housing_cos
    direction_cosine = float(
        abs(np.vdot(recovered_vector, axis)) / (np.linalg.norm(recovered_vector) + 1e-12)
    )
    recovered_phase = float(np.degrees(np.arctan2(recovered_cos, recovered_sin)))
    phase_error = float((recovered_phase - gt_phase + 180.0) % 360.0 - 180.0)

    housing_trajectory = trajectory[masks["housing"]].mean(axis=0)
    housing_displacement = housing_trajectory - housing_trajectory.mean(axis=0, keepdims=True)
    gt_waveform = (
        float(motion["amplitude_3d_m"])
        * scale
        * np.sin(2 * np.pi * f0 * times + np.radians(gt_phase))[:, None]
        * axis[None, :]
    )
    gt_waveform -= gt_waveform.mean(axis=0, keepdims=True)
    waveform_nrmse = float(
        np.linalg.norm(housing_displacement - gt_waveform)
        / (np.linalg.norm(gt_waveform) + 1e-12)
    )
    amplitude_ratio = recovered_amplitude / gt_amplitude_mm
    static_leakage = population["static"]["phasor_amplitude_mm"] / (recovered_amplitude + 1e-12)
    result.update(
        {
            "housing": population["housing"],
            "static": population["static"],
            "recovered_in_axis_amplitude_mm": recovered_amplitude,
            "amplitude_ratio": float(amplitude_ratio),
            "recovered_phase_deg": recovered_phase,
            "phase_error_deg": phase_error,
            "absolute_phase_error_deg": abs(phase_error),
            "direction_cosine": direction_cosine,
            "waveform_nrmse": waveform_nrmse,
            "static_leakage_ratio": float(static_leakage),
        }
    )
    result["recovery_pass"] = bool(
        0.8 <= amplitude_ratio <= 1.25
        and abs(phase_error) <= 10.0
        and direction_cosine >= 0.95
        and static_leakage <= 0.10
    )
    return result


def region_image_metrics(render: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    rendered = np.asarray(render, dtype=np.float64)
    expected = np.asarray(target, dtype=np.float64)
    selection = np.asarray(mask, dtype=bool)
    if rendered.shape != expected.shape or rendered.shape[:2] != selection.shape:
        raise ValueError("Image and mask shapes are incompatible")
    if not selection.any():
        raise ValueError("Cannot evaluate an empty image region")
    difference = np.abs(rendered - expected)
    return {
        "housing_l1": float(difference[selection].mean()),
        "background_l1": float(difference[~selection].mean()),
        "full_l1": float(difference.mean()),
        "full_psnr": float(-10.0 * np.log10(np.mean((rendered - expected) ** 2) + 1e-12)),
    }


def evaluate_file(path: Path, scene: Path) -> dict[str, Any]:
    data = np.load(path)
    trajectory = data["traj"]
    motion, _, scale = load_metadata(scene)
    if "times_physical" in data:
        times = data["times_physical"]
        time_basis = "stored_physical_seconds"
    else:
        normalized = data["times"]
        if float(np.max(normalized)) <= 1.0:
            times = normalized * int(motion["frame_count"]) / float(
                json.loads((scene / "offsets.json").read_text(encoding="utf-8"))["fps"]
            )
            time_basis = "normalized_loader_time_times_frame_count_over_fps"
        else:
            times = normalized
            time_basis = "legacy_times_assumed_physical_seconds"
    canonical = data["canonical_xyz"]
    opacity = data["opacity"] if "opacity" in data else None
    masks = population_masks(scene, canonical, opacity)
    result = compute_recovery(trajectory, times, masks, motion, scale)
    result["time_basis"] = time_basis
    result["trajectory_artifact"] = str(path)
    result["scene"] = str(scene)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("--scene", type=Path, default=DATA_ROOT / "w11_s1_v4_short20")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate_file(args.trajectories, args.scene)
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
