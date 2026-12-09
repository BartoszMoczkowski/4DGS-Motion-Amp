"""Measure target-band real-image observability from explicit moving/static ROIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import F0_HZ, REPO_ROOT, RUNS_ROOT
from .image_filters import apply_image_filter


def roi_mask(shape: tuple[int, int], rectangles: list[list[float]], exclude: list[list[float]]) -> np.ndarray:
    height, width = shape
    mask = np.zeros(shape, dtype=np.uint8)

    def bounds(rectangle: list[float]) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = rectangle
        return (
            max(0, int(round(x0 * width))),
            max(0, int(round(y0 * height))),
            min(width, int(round(x1 * width))),
            min(height, int(round(y1 * height))),
        )

    for rectangle in rectangles:
        x0, y0, x1, y1 = bounds(rectangle)
        mask[y0:y1, x0:x1] = 255
    for rectangle in exclude:
        x0, y0, x1, y1 = bounds(rectangle)
        mask[y0:y1, x0:x1] = 0
    return mask


def select_points(image: np.ndarray, mask: np.ndarray, maximum: int) -> np.ndarray:
    points = cv2.goodFeaturesToTrack(
        image,
        maxCorners=maximum,
        qualityLevel=0.01,
        minDistance=24,
        mask=mask,
        blockSize=7,
    )
    if points is None:
        return np.empty((0, 2), dtype=np.float32)
    return points[:, 0, :].astype(np.float32)


def template_patch(image: np.ndarray, x: float, y: float, radius: int) -> np.ndarray:
    ix, iy = int(round(x)), int(round(y))
    return image[iy - radius:iy + radius + 1, ix - radius:ix + radius + 1]


def track_template(
    frames: list[np.ndarray], points: np.ndarray, patch_radius: int = 12, search_radius: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    height, width = frames[0].shape
    tracks = np.full((len(frames), len(points), 2), np.nan, dtype=np.float64)
    correlations = np.zeros((len(frames), len(points)), dtype=np.float64)
    templates = [template_patch(frames[0], x, y, patch_radius) for x, y in points]
    for frame_index, image in enumerate(frames):
        for point_index, ((x, y), template) in enumerate(zip(points, templates)):
            ix, iy = int(round(x)), int(round(y))
            x0 = ix - search_radius - patch_radius
            y0 = iy - search_radius - patch_radius
            size = 2 * (patch_radius + search_radius) + 1
            roi = image[y0:y0 + size, x0:x0 + size]
            if roi.shape != (size, size) or template.shape != (2 * patch_radius + 1, 2 * patch_radius + 1):
                continue
            response = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (mx, my) = cv2.minMaxLoc(response)
            dx = dy = 0.0
            if 1 <= mx < response.shape[1] - 1 and 1 <= my < response.shape[0] - 1:
                denominator_x = 2 * (2 * response[my, mx] - response[my, mx + 1] - response[my, mx - 1])
                denominator_y = 2 * (2 * response[my, mx] - response[my + 1, mx] - response[my - 1, mx])
                if abs(denominator_x) > 1e-6:
                    dx = float(np.clip((response[my, mx + 1] - response[my, mx - 1]) / denominator_x, -1, 1))
                if abs(denominator_y) > 1e-6:
                    dy = float(np.clip((response[my + 1, mx] - response[my - 1, mx]) / denominator_y, -1, 1))
            tracks[frame_index, point_index] = (x - search_radius + mx + dx, y - search_radius + my + dy)
            correlations[frame_index, point_index] = peak
    return tracks, correlations


def track_lk(frames: list[np.ndarray], points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tracks = np.full((len(frames), len(points), 2), np.nan, dtype=np.float64)
    forward_backward = np.full((len(frames), len(points)), np.nan, dtype=np.float64)
    if len(points) == 0:
        return tracks, forward_backward
    tracks[0] = points
    current = points[:, None, :].astype(np.float32)
    for frame_index in range(1, len(frames)):
        previous_points = current.copy()
        following, status, _ = cv2.calcOpticalFlowPyrLK(
            frames[frame_index - 1], frames[frame_index], current, None,
            winSize=(31, 31), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.005),
        )
        if following is None:
            current = np.full_like(current, np.nan)
            continue
        backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            frames[frame_index], frames[frame_index - 1], following, None,
            winSize=(31, 31), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.005),
        )
        valid = status.reshape(-1).astype(bool) & backward_status.reshape(-1).astype(bool)
        fb = np.linalg.norm(previous_points[:, 0, :] - backward[:, 0, :], axis=1)
        valid &= np.isfinite(following[:, 0, :]).all(axis=1) & np.isfinite(fb)
        tracks[frame_index, valid] = following[valid, 0, :]
        forward_backward[frame_index, valid] = fb[valid]
        current = following
        current[~valid] = np.nan
    return tracks, forward_backward


def detrended_principal(uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    displacement = uv - uv[0]
    indices = np.arange(len(uv), dtype=np.float64)
    detrended = displacement.copy()
    for dimension in range(2):
        coefficients = np.polyfit(indices, displacement[:, dimension], 1)
        detrended[:, dimension] -= np.polyval(coefficients, indices)
    excursion = float(np.linalg.norm(detrended, axis=1).max())
    covariance = np.cov(detrended.T)
    _, eigenvectors = np.linalg.eigh(covariance)
    principal = eigenvectors[:, -1]
    return detrended @ principal, principal, excursion


def harmonic_fit(signal: np.ndarray, times: np.ndarray, frequency: float) -> tuple[float, float, complex]:
    design = np.stack([
        np.ones_like(times),
        np.cos(2 * np.pi * frequency * times),
        np.sin(2 * np.pi * frequency * times),
    ], axis=1)
    coefficients = np.linalg.pinv(design) @ signal
    fitted = design @ coefficients
    r2 = 1.0 - np.sum((signal - fitted) ** 2) / (np.sum((signal - signal.mean()) ** 2) + 1e-12)
    amplitude = float(np.hypot(coefficients[1], coefficients[2]))
    phasor = complex(coefficients[1], -coefficients[2])
    return amplitude, float(r2), phasor


def frequency_scan(signal: np.ndarray, times: np.ndarray) -> tuple[float, float]:
    nyquist = 0.5 / np.median(np.diff(times))
    frequencies = np.linspace(0.5, min(9.5, nyquist * 0.95), 91)
    best_frequency = 0.0
    best_r2 = -np.inf
    for frequency in frequencies:
        _, r2, _ = harmonic_fit(signal, times, float(frequency))
        if r2 > best_r2:
            best_frequency = float(frequency)
            best_r2 = r2
    return best_frequency, float(best_r2)


def analyze_track(uv: np.ndarray, times: np.ndarray, frequency: float, scan: bool = False) -> dict:
    finite_fraction = float(np.isfinite(uv).all(axis=1).mean())
    if finite_fraction < 0.9:
        return {
            "finite_fraction": finite_fraction,
            "bounded": False,
            "amplitude_px": 0.0,
            "r2": 0.0,
            "phasor_xy": [[0.0, 0.0], [0.0, 0.0]],
            "windows": [{"amplitude": 0.0, "r2": 0.0}, {"amplitude": 0.0, "r2": 0.0}],
            "best_frequency_hz": 0.0,
            "best_r2": 0.0,
        }
    signal, principal, excursion = detrended_principal(uv)
    amplitude, r2, _ = harmonic_fit(signal, times, frequency)
    design = np.stack([
        np.ones_like(times),
        np.cos(2 * np.pi * frequency * times),
        np.sin(2 * np.pi * frequency * times),
    ], axis=1)
    displacement = uv - uv[0]
    coefficients = np.linalg.pinv(design) @ displacement
    phasors = coefficients[1] - 1j * coefficients[2]
    windows = []
    for start, end in ((0, len(uv) // 2), (len(uv) // 2, len(uv))):
        window_signal, _, _ = detrended_principal(uv[start:end])
        window_amplitude, window_r2, _ = harmonic_fit(window_signal, times[start:end], frequency)
        windows.append({"amplitude": window_amplitude, "r2": window_r2})
    result = {
        "finite_fraction": finite_fraction,
        "bounded": excursion <= 15.0,
        "max_excursion_px": excursion,
        "amplitude_px": amplitude,
        "r2": r2,
        "phasor_xy": [[value.real, value.imag] for value in phasors],
        "principal_xy": principal.tolist(),
        "windows": windows,
    }
    if scan:
        best_frequency, best_r2 = frequency_scan(signal, times)
        result["best_frequency_hz"] = best_frequency
        result["best_r2"] = best_r2
    return result


def tracking_stable(metrics: dict, quality: float, method: str) -> bool:
    if not metrics.get("bounded", False):
        return False
    if method == "template":
        return quality >= 0.5
    return quality <= 0.25


def moving_pass(metrics: dict, stable: bool) -> bool:
    return bool(
        stable
        and metrics["amplitude_px"] >= 0.05
        and metrics["r2"] >= 0.5
        and all(window["amplitude"] >= 0.05 and window["r2"] >= 0.5 for window in metrics["windows"])
    )


def static_pass(metrics: dict, stable: bool) -> bool:
    return bool(stable and not (metrics["amplitude_px"] >= 0.05 and metrics["r2"] >= 0.5))


def camera_times(offsets: dict, camera: str, frames: int) -> np.ndarray:
    exposure = float(offsets.get("exposure_s", 0.01))
    frame_times_map = offsets.get("frame_times_s")
    if isinstance(frame_times_map, dict) and camera in frame_times_map:
        raw = frame_times_map[camera][:frames]
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 1 or len(arr) != frames:
            raise ValueError(
                f"frame_times_s[{camera!r}] has length {len(arr)}, expected {frames}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in frame_times_s[{camera!r}]")
        return arr + exposure / 2.0
    fps = float(offsets["fps"])
    delta = float(offsets["offsets_s"][camera])
    drift = float(offsets.get("drift_s_per_s", {}).get(camera, 0.0))
    return (1.0 + drift) * np.arange(frames, dtype=np.float64) / fps + delta + exposure / 2


def save_preview(
    path: Path,
    image: np.ndarray,
    moving: np.ndarray,
    static: np.ndarray,
    rectangles: dict,
    tracked: np.ndarray | None = None,
) -> None:
    preview = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for name, color in (("moving", (0, 0, 255)), ("static", (0, 255, 0)), ("exclude", (255, 0, 0))):
        mask = roi_mask(image.shape, rectangles.get(name, []), [])
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(preview, contours, -1, color, 3)
    for point in moving:
        cv2.circle(preview, tuple(np.rint(point).astype(int)), 7, (0, 0, 255), 2)
    for point in static:
        cv2.circle(preview, tuple(np.rint(point).astype(int)), 7, (0, 255, 0), 2)
    if tracked is not None and np.isfinite(tracked).all():
        cv2.circle(preview, tuple(np.rint(tracked).astype(int)), 14, (255, 0, 255), 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.resize(preview, (1600, 900)))


def process_camera(
    scene: Path,
    offsets: dict,
    camera: str,
    rectangles: dict,
    frames: int,
    maximum: int,
    method: str,
    frequency: float,
    out: Path,
    filter_name: str = "raw",
    mask_overrides: dict[str, np.ndarray] | None = None,
    point_overrides: dict[str, np.ndarray] | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    files = sorted((scene / camera).glob("frame_*.jpg"))[:frames]
    if not files:
        files = sorted((scene / camera).glob("frame_*.png"))[:frames]
    images = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in files]
    if any(image is None for image in images) or len(images) != frames:
        raise ValueError(f"Could not load {frames} frames for {camera}")
    for index, image in enumerate(images):
        images[index] = apply_image_filter(image, filter_name)
    if mask_overrides is None:
        moving_mask = roi_mask(images[0].shape, rectangles["moving"], rectangles.get("exclude", []))
        static_mask = roi_mask(images[0].shape, rectangles["static"], rectangles.get("exclude", []))
    else:
        moving_mask = mask_overrides["moving"]
        static_mask = mask_overrides["static"]
    if point_overrides is None:
        moving = select_points(images[0], moving_mask, maximum)
        static = select_points(images[0], static_mask, maximum)
    else:
        moving = point_overrides["moving"].astype(np.float32)
        static = point_overrides["static"].astype(np.float32)
    save_preview(out / "previews" / f"{camera}_rois.jpg", images[0], moving, static, rectangles)
    if len(moving) < 4 or len(static) < 4:
        raise ValueError(f"Insufficient ROI features for {camera}: {len(moving)} moving, {len(static)} static")
    track = track_template if method == "template" else track_lk
    moving_tracks, moving_quality = track(images, moving)
    static_tracks, static_quality = track(images, static)
    times = camera_times(offsets, camera, frames)
    moving_quality_summary = np.nanmedian(moving_quality, axis=0)
    static_quality_summary = np.nanmedian(static_quality, axis=0)
    raw_static = [analyze_track(uv, times, frequency) for uv in static_tracks.transpose(1, 0, 2)]
    static_stable = np.asarray([
        tracking_stable(metrics, quality, method)
        for metrics, quality in zip(raw_static, static_quality_summary)
    ])
    static_displacement = static_tracks - static_tracks[0]
    if static_stable.sum() >= 4:
        common = np.median(static_displacement[:, static_stable], axis=1)
        common_available = True
    else:
        common = np.zeros_like(static_displacement[:, 0])
        common_available = False
    corrected_tracks = moving_tracks - common[:, None, :]
    raw_moving = [analyze_track(uv, times, frequency) for uv in moving_tracks.transpose(1, 0, 2)]
    corrected = [analyze_track(uv, times, frequency, scan=True) for uv in corrected_tracks.transpose(1, 0, 2)]
    selected = corrected if common_available else raw_moving
    moving_stable = np.asarray([
        tracking_stable(metrics, quality, method)
        for metrics, quality in zip(selected, moving_quality_summary)
    ])
    moving_valid = np.asarray([moving_pass(metrics, stable) for metrics, stable in zip(selected, moving_stable)])
    static_valid = np.asarray([static_pass(metrics, stable) for metrics, stable in zip(raw_static, static_stable)])
    static_leakage = np.asarray([
        stable and metrics["amplitude_px"] >= 0.05 and metrics["r2"] >= 0.5
        for metrics, stable in zip(raw_static, static_stable)
    ])
    valid_phasors = np.asarray([metrics["phasor_xy"] for metrics, valid in zip(selected, moving_valid) if valid])
    if len(valid_phasors):
        unit = valid_phasors / np.maximum(np.linalg.norm(valid_phasors, axis=1, keepdims=True), 1e-12)
        coherence = np.abs(unit.mean(axis=0)).tolist()
    else:
        coherence = [0.0, 0.0]
    best_index = int(np.argmax([metrics.get("r2", -np.inf) for metrics in selected]))
    best_signal, _, _ = detrended_principal(corrected_tracks[:, best_index])
    for label, frame_index in (("minimum", int(np.argmin(best_signal))), ("maximum", int(np.argmax(best_signal)))):
        save_preview(
            out / "previews" / f"{camera}_{label}.jpg",
            images[frame_index], moving, static, rectangles, corrected_tracks[frame_index, best_index],
        )
    summary = {
        "method": method,
        "filter": filter_name,
        "frames": frames,
        "moving_candidates": len(moving),
        "static_candidates": len(static),
        "common_mode_available": common_available,
        "common_mode_amplitude_px": harmonic_fit(
            np.linalg.norm(common - common[0], axis=1), times, frequency
        )[0],
        "moving_stable": int(moving_stable.sum()),
        "moving_valid": int(moving_valid.sum()),
        "static_stable": int(static_stable.sum()),
        "static_valid": int(static_valid.sum()),
        "static_target_band_leakage": int(static_leakage.sum()),
        "housing_phase_coherence_xy": coherence,
        "moving_median_r2": float(np.median([metrics["r2"] for metrics in selected])),
        "moving_median_amplitude_px": float(np.median([metrics["amplitude_px"] for metrics in selected])),
        "raw_moving_median_r2": float(np.median([metrics["r2"] for metrics in raw_moving])),
        "raw_moving_median_amplitude_px": float(np.median([metrics["amplitude_px"] for metrics in raw_moving])),
        "corrected_moving_median_r2": float(np.median([metrics["r2"] for metrics in corrected])),
        "corrected_moving_median_amplitude_px": float(np.median([metrics["amplitude_px"] for metrics in corrected])),
        "moving_max_r2": float(np.max([metrics["r2"] for metrics in selected])),
        "moving_median_best_frequency_hz": float(np.median([metrics["best_frequency_hz"] for metrics in corrected])),
        "moving_max_best_r2": float(np.max([metrics["best_r2"] for metrics in corrected])),
        "camera_pass": bool(moving_valid.sum() >= 16 and static_valid.sum() >= 16),
        "moving_metrics": selected,
        "raw_moving_metrics": raw_moving,
        "corrected_moving_metrics": corrected,
        "static_metrics": raw_static,
    }
    arrays = {
        f"{camera}_moving_points": moving,
        f"{camera}_static_points": static,
        f"{camera}_moving_tracks": moving_tracks,
        f"{camera}_corrected_tracks": corrected_tracks,
        f"{camera}_static_tracks": static_tracks,
        f"{camera}_moving_quality": moving_quality,
        f"{camera}_static_quality": static_quality,
        f"{camera}_moving_valid": moving_valid,
        f"{camera}_static_valid": static_valid,
        f"{camera}_times": times,
    }
    return summary, arrays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=REPO_ROOT / "data/multipleview/turbine_r1_missing_6")
    parser.add_argument("--rois", type=Path, default=Path(__file__).parent / "configs/real_turbine_rois.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cameras", nargs="+")
    parser.add_argument("--frames", type=int, default=261)
    parser.add_argument("--max-tracks", type=int, default=40)
    parser.add_argument("--method", choices=["template", "lk"], default="template")
    parser.add_argument("--filter", default="raw")
    parser.add_argument("--frequency", type=float, default=F0_HZ)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    offsets = json.loads((args.scene / "offsets.json").read_text(encoding="utf-8"))
    rois = json.loads(args.rois.read_text(encoding="utf-8"))
    cameras = args.cameras or list(rois)
    report = {
        "scene": str(args.scene),
        "frequency_hz": args.frequency,
        "method": args.method,
        "cameras": {},
    }
    arrays: dict[str, np.ndarray] = {}
    for camera in cameras:
        print(f"{camera}: tracking {args.frames} frames with {args.method}", flush=True)
        summary, camera_arrays = process_camera(
            args.scene, offsets, camera, rois[camera], args.frames,
            args.max_tracks, args.method, args.frequency, args.out,
            filter_name=args.filter,
        )
        report["cameras"][camera] = summary
        arrays.update(camera_arrays)
        print(json.dumps({key: value for key, value in summary.items() if not key.endswith("metrics")}, indent=2), flush=True)
    passing = [camera for camera, summary in report["cameras"].items() if summary["camera_pass"]]
    report["passing_cameras"] = passing
    report["observation_gate_pass"] = len(passing) >= 2
    (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.out / "tracks.npz", **arrays)
    lines = [
        "# Real observability audit",
        "",
        f"Method: {args.method}; frequency: {args.frequency:.9f} Hz",
        "",
        "| Camera | Moving valid | Static valid | Median R² | Median amplitude (px) | Max R² | Common mode | Pass |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for camera, summary in report["cameras"].items():
        lines.append(
            f"| {camera} | {summary['moving_valid']} | {summary['static_valid']} | "
            f"{summary['moving_median_r2']:.4f} | {summary['moving_median_amplitude_px']:.4f} | "
            f"{summary['moving_max_r2']:.4f} | {summary['common_mode_available']} | {summary['camera_pass']} |"
        )
    lines.extend(["", f"Passing cameras: {', '.join(passing) or 'none'}", f"Observation gate: {'PASS' if report['observation_gate_pass'] else 'FAIL'}"])
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"passing_cameras": passing, "observation_gate_pass": report["observation_gate_pass"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
