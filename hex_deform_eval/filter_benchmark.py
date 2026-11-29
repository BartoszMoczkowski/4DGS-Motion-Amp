"""Compare fixed image filters on synthetic GT and controlled real motion evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import F0_HZ, REPO_ROOT, RUNS_ROOT
from .image_filters import FILTER_NAMES
from .real_observability import camera_times, detrended_principal, process_camera


def projected_gt_direction(scene: Path, camera: str) -> np.ndarray:
    motion = json.loads((scene / "gt_motion_info.json").read_text(encoding="utf-8"))
    cameras = json.loads((scene / "cameras_gt.json").read_text(encoding="utf-8"))
    record = next(item for item in cameras["cameras"] if item["folder"] == camera)
    c2w = np.asarray(record["c2w"], dtype=np.float64).reshape(4, 4)
    w2c = np.linalg.inv(c2w)
    center = np.asarray(motion["housing_center"], dtype=np.float64)
    axis = np.asarray(motion["axis"], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    point = w2c[:3, :3] @ center + w2c[:3, 3]
    direction = w2c[:3, :3] @ axis
    fx = float(cameras["intrinsics"]["fx"])
    fy = float(cameras["intrinsics"]["fy"])
    du = fx * (direction[0] * point[2] - point[0] * direction[2]) / point[2] ** 2
    dv = fy * (direction[1] * point[2] - point[1] * direction[2]) / point[2] ** 2
    projected = np.array([du, dv])
    return projected / np.linalg.norm(projected)


def detrend(uv: np.ndarray) -> np.ndarray:
    displacement = uv - uv[0]
    indices = np.arange(len(uv), dtype=np.float64)
    for dimension in range(2):
        coefficients = np.polyfit(indices, displacement[:, dimension], 1)
        displacement[:, dimension] -= np.polyval(coefficients, indices)
    return displacement


def directional_motion_metrics(
    tracks: np.ndarray,
    static_tracks: np.ndarray,
    times: np.ndarray,
    direction: np.ndarray,
    gt_amplitude: float,
) -> dict:
    centered_frames = np.arange(len(times), dtype=np.float64)
    centered_frames -= centered_frames.mean()
    centered_frames /= max(centered_frames.max(), 1.0)
    design = np.stack([
        np.ones_like(times),
        centered_frames,
        np.cos(2 * np.pi * F0_HZ * times),
        np.sin(2 * np.pi * F0_HZ * times),
    ], axis=1)
    inverse = np.linalg.pinv(design)

    def fit_population(population: np.ndarray) -> tuple[np.ndarray, list[float], list[float]]:
        coefficients = []
        r2_values = []
        amplitudes = []
        for uv in population.transpose(1, 0, 2):
            if not np.isfinite(uv).all():
                continue
            detrended = detrend(uv)
            signal = detrended @ direction
            if np.linalg.norm(detrended, axis=1).max() > 15.0:
                continue
            coefficient = inverse @ signal
            fitted = design @ coefficient
            r2 = 1.0 - np.sum((signal - fitted) ** 2) / (np.sum((signal - signal.mean()) ** 2) + 1e-12)
            coefficients.append(coefficient)
            r2_values.append(float(r2))
            amplitudes.append(float(np.hypot(coefficient[2], coefficient[3])))
        return np.asarray(coefficients), r2_values, amplitudes

    coefficients, r2_values, amplitudes = fit_population(tracks)
    static_coefficients, _, static_amplitudes = fit_population(static_tracks)
    if len(coefficients) == 0:
        return {"stable_tracks": 0}
    mean_coefficient = coefficients.mean(axis=0)
    recovered_amplitude = float(np.hypot(mean_coefficient[2], mean_coefficient[3]))
    recovered_phase = float(np.degrees(np.arctan2(mean_coefficient[2], mean_coefficient[3])))
    phase_error = float((recovered_phase + 180.0) % 360.0 - 180.0)
    static_mean = static_coefficients.mean(axis=0) if len(static_coefficients) else np.zeros(4)
    static_amplitude = float(np.hypot(static_mean[2], static_mean[3]))
    fitted_mean = design[:, 2:] @ mean_coefficient[2:]
    gt_signal = gt_amplitude * np.sin(2 * np.pi * F0_HZ * times)
    gt_signal -= gt_signal.mean()
    waveform_nrmse = float(np.linalg.norm(fitted_mean - gt_signal) / (np.linalg.norm(gt_signal) + 1e-12))
    return {
        "stable_tracks": len(coefficients),
        "amplitude_ratio": recovered_amplitude / gt_amplitude,
        "absolute_phase_error_deg": abs(phase_error),
        "median_track_amplitude_ratio": float(np.median(amplitudes) / gt_amplitude),
        "median_r2": float(np.median(r2_values)),
        "waveform_nrmse": waveform_nrmse,
        "static_leakage_ratio": static_amplitude / (recovered_amplitude + 1e-12),
        "static_median_amplitude_ratio": float(np.median(static_amplitudes) / gt_amplitude) if static_amplitudes else 0.0,
        "recovery_pass": bool(
            0.8 <= recovered_amplitude / gt_amplitude <= 1.25
            and abs(phase_error) <= 10.0
            and static_amplitude / (recovered_amplitude + 1e-12) <= 0.10
        ),
    }


def complex_track_fit(tracks: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered_frames = np.arange(len(times), dtype=np.float64)
    centered_frames -= centered_frames.mean()
    centered_frames /= max(centered_frames.max(), 1.0)
    design = np.stack([
        np.ones_like(times),
        centered_frames,
        np.cos(2 * np.pi * F0_HZ * times),
        np.sin(2 * np.pi * F0_HZ * times),
    ], axis=1)
    inverse = np.linalg.pinv(design)
    count = tracks.shape[1]
    phasors = np.full((count, 2), np.nan + 1j * np.nan)
    r2_values = np.full(count, np.nan)
    stable = np.zeros(count, dtype=bool)
    for track_index, uv in enumerate(tracks.transpose(1, 0, 2)):
        if not np.isfinite(uv).all() or np.linalg.norm(detrend(uv), axis=1).max() > 15.0:
            continue
        coefficients = inverse @ uv
        phasor = coefficients[2] + 1j * coefficients[3]
        fitted = design @ coefficients
        r2 = 1.0 - np.sum((uv - fitted) ** 2) / (np.sum((uv - uv.mean(axis=0)) ** 2) + 1e-12)
        phasors[track_index] = phasor
        r2_values[track_index] = r2
        stable[track_index] = True
    return phasors, r2_values, stable


def complex_gain_metrics(
    tracks: np.ndarray,
    reference_tracks: np.ndarray,
    static_tracks: np.ndarray,
    times: np.ndarray,
) -> dict:
    measured, r2_values, stable = complex_track_fit(tracks, times)
    expected, _, expected_stable = complex_track_fit(reference_tracks, times)
    valid = stable & expected_stable & (np.abs(expected) > 1e-12).any(axis=1)
    static_measured, _, static_stable = complex_track_fit(static_tracks, times)
    if not valid.any():
        return {"stable_tracks": 0}
    measured = measured[valid]
    expected = expected[valid]
    gain = np.sum(np.conj(expected) * measured) / np.sum(np.abs(expected) ** 2)
    amplitude_ratio = float(np.abs(gain))
    phase_error = abs(float(np.degrees(np.angle(gain))))
    recovered_rms = float(np.sqrt(np.mean(np.abs(measured) ** 2)))
    static_rms = float(np.sqrt(np.mean(np.abs(static_measured[static_stable]) ** 2))) if static_stable.any() else 0.0
    per_track_ratio = np.linalg.norm(measured, axis=1) / np.linalg.norm(expected, axis=1)
    return {
        "stable_tracks": int(valid.sum()),
        "amplitude_ratio": amplitude_ratio,
        "absolute_phase_error_deg": phase_error,
        "median_track_amplitude_ratio": float(np.median(per_track_ratio)),
        "median_r2": float(np.median(r2_values[valid])),
        "static_leakage_ratio": static_rms / (recovered_rms + 1e-12),
        "recovery_pass": bool(
            0.8 <= amplitude_ratio <= 1.25
            and phase_error <= 10.0
            and static_rms / (recovered_rms + 1e-12) <= 0.10
        ),
    }


def reference_points(reference: np.lib.npyio.NpzFile, camera_index: int, maximum: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    complete = reference["complete_tracks"]
    housing = reference["is_housing"] & complete
    static = ~reference["is_housing"] & complete
    rng = np.random.default_rng(42)
    housing_indices = np.flatnonzero(housing)
    static_indices = np.flatnonzero(static)
    if len(housing_indices) > maximum:
        housing_indices = np.sort(rng.choice(housing_indices, maximum, replace=False))
    if len(static_indices) > maximum:
        static_indices = np.sort(rng.choice(static_indices, maximum, replace=False))
    points = {
        "moving": reference["source_uv"][camera_index, 0, housing_indices],
        "static": reference["source_uv"][camera_index, 0, static_indices],
    }
    selected = {"housing_indices": housing_indices, "static_indices": static_indices}
    return points, selected


def segmentation_metrics(summary: dict, arrays: dict[str, np.ndarray], camera: str) -> dict:
    moving_valid = arrays[f"{camera}_moving_valid"]
    static_valid = arrays[f"{camera}_static_valid"]
    true_positive = int(moving_valid.sum())
    true_negative = int(static_valid.sum())
    housing_count = len(moving_valid)
    static_count = len(static_valid)
    sensitivity = true_positive / housing_count if housing_count else 0.0
    specificity = true_negative / static_count if static_count else 0.0
    return {
        "true_positive": true_positive,
        "true_negative": true_negative,
        "housing_count": housing_count,
        "static_count": static_count,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "static_target_band_leakage": summary["static_target_band_leakage"],
    }


def synthetic_masks(scene: Path, camera: str) -> dict[str, np.ndarray]:
    moving = cv2.imread(
        str(scene / "motion_masks" / camera / "frame_00001.png"), cv2.IMREAD_GRAYSCALE
    )
    if moving is None:
        raise FileNotFoundError(f"Missing GT mask for {camera}")
    moving = np.where(moving > 0, 255, 0).astype(np.uint8)
    moving = cv2.erode(moving, np.ones((3, 3), dtype=np.uint8))
    static = cv2.bitwise_not(moving)
    static = cv2.erode(static, np.ones((15, 15), dtype=np.uint8))
    return {"moving": moving, "static": static}


def compact_summary(summary: dict) -> dict:
    return {
        key: value for key, value in summary.items()
        if key not in {"moving_metrics", "raw_moving_metrics", "corrected_moving_metrics", "static_metrics"}
    }


def run(args: argparse.Namespace) -> dict:
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    offsets = json.loads((args.scene / "offsets.json").read_text(encoding="utf-8"))
    motion = json.loads((args.scene / "gt_motion_info.json").read_text(encoding="utf-8")) if args.kind == "synthetic" else None
    reference = np.load(args.reference_tracks) if args.kind == "synthetic" else None
    rois = json.loads(args.rois.read_text(encoding="utf-8")) if args.kind == "real" else None
    report = {"kind": args.kind, "scene": str(args.scene), "frequency_hz": F0_HZ, "filters": {}}
    for filter_name in args.filters:
        filter_result = {"cameras": {}}
        for camera in args.cameras:
            print(f"{args.kind} {filter_name} {camera}", flush=True)
            rectangles = rois[camera] if rois is not None else {"moving": [], "static": [], "exclude": []}
            masks = synthetic_masks(args.scene, camera) if args.kind == "synthetic" else None
            points = None
            selected = None
            if args.kind == "synthetic":
                camera_index = int(camera[-2:]) - 1
                points, selected = reference_points(reference, camera_index, args.max_tracks)
            summary, arrays = process_camera(
                args.scene, offsets, camera, rectangles, args.frames,
                args.max_tracks, "template", F0_HZ, args.out / filter_name,
                filter_name=filter_name, mask_overrides=masks, point_overrides=points,
            )
            entry = {"observability": compact_summary(summary)}
            entry["segmentation"] = segmentation_metrics(summary, arrays, camera)
            if args.kind == "synthetic":
                tracks = arrays[f"{camera}_corrected_tracks"]
                static_tracks = arrays[f"{camera}_static_tracks"]
                times = arrays[f"{camera}_times"]
                reference_tracks = reference["source_uv"][camera_index, :args.frames][:, selected["housing_indices"]]
                entry["gt_motion"] = complex_gain_metrics(
                    tracks, reference_tracks, static_tracks, times
                )
            filter_result["cameras"][camera] = entry
            np.savez_compressed(args.out / filter_name / f"{camera}_tracks.npz", **arrays)
            print(json.dumps({
                "moving_valid": summary["moving_valid"],
                "static_valid": summary["static_valid"],
                "gt_motion": entry.get("gt_motion"),
            }), flush=True)
        observability = [entry["observability"] for entry in filter_result["cameras"].values()]
        segmentation = [entry["segmentation"] for entry in filter_result["cameras"].values()]
        filter_result["aggregate"] = {
            "moving_valid": int(sum(item["moving_valid"] for item in observability)),
            "static_valid": int(sum(item["static_valid"] for item in observability)),
            "static_target_band_leakage": int(sum(item["static_target_band_leakage"] for item in observability)),
            "median_camera_r2": float(np.median([item["moving_median_r2"] for item in observability])),
            "median_camera_amplitude_px": float(np.median([item["moving_median_amplitude_px"] for item in observability])),
            "mean_balanced_accuracy": float(np.mean([item["balanced_accuracy"] for item in segmentation])),
            "passing_cameras": int(sum(item["camera_pass"] for item in observability)),
        }
        if args.kind == "synthetic":
            gt = [entry["gt_motion"] for entry in filter_result["cameras"].values()]
            filter_result["aggregate"].update({
                "median_amplitude_ratio": float(np.median([item["amplitude_ratio"] for item in gt])),
                "median_absolute_phase_error_deg": float(np.median([item["absolute_phase_error_deg"] for item in gt])),
                "median_gt_r2": float(np.median([item["median_r2"] for item in gt])),
                "median_static_leakage_ratio": float(np.median([item["static_leakage_ratio"] for item in gt])),
                "recovery_passing_cameras": int(sum(item["recovery_pass"] for item in gt)),
            })
        report["filters"][filter_name] = filter_result
    (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_report(args.out / "report.md", report)
    return report


def write_report(path: Path, report: dict) -> None:
    lines = ["# Image-filter motion/segmentation benchmark", "", f"Scene: `{report['scene']}`", ""]
    if report["kind"] == "synthetic":
        lines.extend([
            "| Filter | Median amplitude ratio | Median phase error | Median GT R² | Recovery cameras | Moving valid | Static valid | Balanced accuracy |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name, result in report["filters"].items():
            item = result["aggregate"]
            lines.append(
                f"| {name} | {item['median_amplitude_ratio']:.3f} | {item['median_absolute_phase_error_deg']:.2f}° | "
                f"{item['median_gt_r2']:.3f} | {item['recovery_passing_cameras']} | {item['moving_valid']} | "
                f"{item['static_valid']} | {item['mean_balanced_accuracy']:.3f} |"
            )
    else:
        lines.extend([
            "| Filter | Moving valid | Static valid | Static leakage | Median R² | Median amplitude | Passing cameras |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for name, result in report["filters"].items():
            item = result["aggregate"]
            lines.append(
                f"| {name} | {item['moving_valid']} | {item['static_valid']} | {item['static_target_band_leakage']} | "
                f"{item['median_camera_r2']:.3f} | {item['median_camera_amplitude_px']:.3f} px | {item['passing_cameras']} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["real", "synthetic"], required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rois", type=Path, default=Path(__file__).parent / "configs/real_turbine_rois.json")
    parser.add_argument("--reference-tracks", type=Path, default=RUNS_ROOT / "triangulated_tracks_dense/tracks.npz")
    parser.add_argument("--cameras", nargs="+", required=True)
    parser.add_argument("--filters", nargs="+", choices=FILTER_NAMES, default=list(FILTER_NAMES))
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--max-tracks", type=int, default=40)
    args = parser.parse_args()
    report = run(args)
    print(json.dumps({name: result["aggregate"] for name, result in report["filters"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
