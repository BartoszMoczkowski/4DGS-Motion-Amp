"""Audit source GT, converted Gaussian projection, and observed mask trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import DATA_ROOT, REPO_ROOT, RUNS_ROOT
from .evaluate import load_metadata
from .known_motion_oracle import DEFAULT_CONFIG, camera_mask, make_scene

MID_EXPOSURE_S = 0.005


def fit_phasor(values: np.ndarray, times: np.ndarray, frequency: float) -> dict[str, np.ndarray]:
    design = np.stack([np.ones_like(times), np.cos(2 * np.pi * frequency * times), np.sin(2 * np.pi * frequency * times)], axis=1)
    coefficients = np.linalg.pinv(design) @ values
    return {"constant": coefficients[0], "cos": coefficients[1], "sin": coefficients[2]}


def phasor_summary(fit: dict[str, np.ndarray], reference_component: int | None = None) -> dict:
    cos = fit["cos"]
    sin = fit["sin"]
    complex_xy = sin + 1j * cos
    component = int(np.argmax(np.hypot(sin, cos))) if reference_component is None else reference_component
    return {
        "amplitude_px": float(np.linalg.norm(complex_xy)),
        "phase_deg": float(np.degrees(np.arctan2(cos[component], sin[component]))),
        "dominant_component": component,
        "complex_xy": complex_xy,
    }


def compare_phasors(predicted: dict, observed: dict) -> dict[str, float]:
    component = observed["dominant_component"]
    pred_fit = {"cos": predicted["cos"], "sin": predicted["sin"]}
    pred = phasor_summary(pred_fit, component)
    pred_z = pred["complex_xy"]
    obs_z = observed["complex_xy"]
    phase_error = (pred["phase_deg"] - observed["phase_deg"] + 180) % 360 - 180
    return {
        "amplitude_ratio": float(pred["amplitude_px"] / observed["amplitude_px"]),
        "phase_error_deg": float(phase_error),
        "direction_cosine": float(abs(np.vdot(pred_z, obs_z)) / (np.linalg.norm(pred_z) * np.linalg.norm(obs_z) + 1e-12)),
        "vector_error_ratio": float(np.linalg.norm(pred_z - obs_z) / (np.linalg.norm(obs_z) + 1e-12)),
    }


def project_production(points: np.ndarray, camera) -> np.ndarray:
    hom = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    projection = camera.full_proj_transform.detach().cpu().numpy()
    clip = hom @ projection
    ndc = clip[:, :2] / clip[:, 3:4]
    return (ndc * 0.5 + 0.5) * np.array([camera.image_width, camera.image_height])


def project_source(points: np.ndarray, c2w: np.ndarray, intrinsics: dict) -> np.ndarray:
    camera_points = (points - c2w[:3, 3]) @ c2w[:3, :3]
    uv = camera_points[:, :2] / camera_points[:, 2:3]
    return uv * np.array([intrinsics["fx"], intrinsics["fy"]]) + np.array([intrinsics["cx"], intrinsics["cy"]])


def mask_centroid(mask: np.ndarray) -> np.ndarray:
    rows, columns = np.nonzero(mask)
    return np.array([columns.mean(), rows.mean()])


def clean_summary(summary: dict) -> dict:
    return {key: value for key, value in summary.items() if key != "complex_xy"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=DATA_ROOT / "w11_s1_v4_short20")
    parser.add_argument("--capture", type=Path, default=REPO_ROOT / "assets/w11_s1_v4/capture")
    parser.add_argument("--out", type=Path, default=RUNS_ROOT / "alignment_audit")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    motion, _, scale = load_metadata(args.scene)
    capture_calibration = json.loads((args.capture / "cameras_gt.json").read_text(encoding="utf-8"))
    source_cameras = {camera["folder"]: camera for camera in capture_calibration["cameras"]}
    intrinsics = capture_calibration["intrinsics"]
    scene, _, _, _ = make_scene(
        DEFAULT_CONFIG,
        args.scene,
        RUNS_ROOT / "known_motion_train15k_seed0/train_out",
        15000,
    )
    segmentation = np.load(args.scene / "gt_segmentation.npz")
    housing = segmentation["points"][segmentation["labels"] == 1].astype(np.float64)
    center = np.asarray(motion["housing_center"], dtype=np.float64)
    axis = np.asarray(motion["axis"], dtype=np.float64)
    amplitude = float(motion["amplitude_3d_m"])
    frequency = float(motion["frequency_hz"])
    grouped = {f"cam{index:02d}": [] for index in range(1, 11)}
    for index in range(len(scene.getTrainCameras())):
        camera = scene.getTrainCameras()[index]
        grouped[camera.cam_name].append(camera)

    result = {"mid_exposure_s": MID_EXPOSURE_S, "cameras": {}}
    preview_data = {}
    for name, cameras in grouped.items():
        cameras.sort(key=lambda camera: camera.frame_idx)
        base_times = np.array([float(camera.physical_time) for camera in cameras])
        capture_times = base_times + MID_EXPOSURE_S
        source_c2w = np.asarray(source_cameras[name]["c2w"]).reshape(4, 4)
        source_centers = []
        converted_uncorrected = []
        converted_corrected = []
        converted_centers = []
        observed = []
        for camera, base_time, capture_time in zip(cameras, base_times, capture_times):
            source_point = center[None, :] + amplitude * np.sin(2 * np.pi * frequency * capture_time) * axis[None, :]
            source_centers.append(project_source(source_point, source_c2w, intrinsics)[0])
            converted_centers.append(project_production(source_point * scale, camera)[0])
            for time_value, destination in ((base_time, converted_uncorrected), (capture_time, converted_corrected)):
                displacement = amplitude * scale * np.sin(2 * np.pi * frequency * time_value) * axis
                projected = project_production(housing + displacement[None, :], camera)
                destination.append(projected.mean(axis=0))
            mask = np.asarray(Image.open(
                args.scene / "motion_masks" / name / f"frame_{camera.frame_idx + 1:05d}.png"
            ).convert("L")) > 127
            observed.append(mask_centroid(mask))
        fits = {
            "observed_mask": fit_phasor(np.asarray(observed), capture_times, frequency),
            "source_gt": fit_phasor(np.asarray(source_centers), capture_times, frequency),
            "converted_center": fit_phasor(np.asarray(converted_centers), capture_times, frequency),
            "converted_uncorrected": fit_phasor(np.asarray(converted_uncorrected), capture_times, frequency),
            "converted_corrected": fit_phasor(np.asarray(converted_corrected), capture_times, frequency),
        }
        summaries = {key: phasor_summary(value) for key, value in fits.items()}
        observed_summary = summaries["observed_mask"]
        source_summary = phasor_summary(fits["source_gt"], observed_summary["dominant_component"])
        camera_result = {
            "stored_projected_amplitude_px": motion["per_camera_projected_amplitudes_px"][name],
            "runtime_rotation_max_abs_error": float(np.max(np.abs(cameras[0].R - source_c2w[:3, :3]))),
            "runtime_translation_max_abs_error": float(np.max(np.abs(
                cameras[0].T - (-source_c2w[:3, :3].T @ (source_c2w[:3, 3] * scale))
            ))),
            "runtime_camera_center": cameras[0].camera_center.detach().cpu().numpy().tolist(),
            "source_camera_center": (source_c2w[:3, 3] * scale).tolist(),
            "summaries": {key: clean_summary(value) for key, value in summaries.items()},
            "source_vs_observed": compare_phasors(fits["source_gt"], observed_summary),
            "converted_center_vs_source": compare_phasors(fits["converted_center"], source_summary),
            "converted_corrected_vs_source": compare_phasors(fits["converted_corrected"], source_summary),
            "converted_uncorrected_vs_observed": compare_phasors(fits["converted_uncorrected"], observed_summary),
            "converted_corrected_vs_observed": compare_phasors(fits["converted_corrected"], observed_summary),
            "mean_mask_minus_source_centroid_px": (np.asarray(observed) - np.asarray(source_centers)).mean(axis=0).tolist(),
            "mean_source_minus_converted_center_px": (np.asarray(source_centers) - np.asarray(converted_centers)).mean(axis=0).tolist(),
            "mean_mask_minus_converted_centroid_px": (np.asarray(observed) - np.asarray(converted_corrected)).mean(axis=0).tolist(),
        }
        result["cameras"][name] = camera_result
        preview_data[name] = {
            "observed": observed[9],
            "source": source_centers[9],
            "converted_center": converted_centers[9],
            "converted": converted_corrected[9],
            "camera": cameras[9],
        }

    for name in ("cam03", "cam04", "cam07", "cam10"):
        data = preview_data[name]
        image = Image.open(args.scene / name / "frame_00010.jpg").convert("RGB")
        draw = ImageDraw.Draw(image)
        for label, point, color in (
            ("mask", data["observed"], (255, 0, 0)),
            ("source", data["source"], (0, 255, 0)),
            ("converted center", data["converted_center"], (255, 200, 0)),
            ("converted points", data["converted"], (0, 80, 255)),
        ):
            x, y = point
            draw.ellipse((x - 20, y - 20, x + 20, y + 20), outline=color, width=5)
            draw.text((x + 25, y - 20), label, fill=color)
        image = image.resize((1600, 900))
        destination = args.out / "previews"
        destination.mkdir(parents=True, exist_ok=True)
        image.save(destination / f"{name}_projection.png")

    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Projected trajectory and coordinate alignment",
        "",
        "Capture motion is authored 5 ms later than the model physical timestamps.",
        "",
        "| Camera | Mask amp px | Source GT amp px | Corrected/source amp ratio | Corrected/source phase | Uncorrected/mask phase | Corrected/mask phase |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, camera in result["cameras"].items():
        lines.append(
            f"| {name} | {camera['summaries']['observed_mask']['amplitude_px']:.4f} "
            f"| {camera['summaries']['source_gt']['amplitude_px']:.4f} "
            f"| {camera['converted_corrected_vs_source']['amplitude_ratio']:.5f} "
            f"| {camera['converted_corrected_vs_source']['phase_error_deg']:.3f}° "
            f"| {camera['converted_uncorrected_vs_observed']['phase_error_deg']:.3f}° "
            f"| {camera['converted_corrected_vs_observed']['phase_error_deg']:.3f}° |"
        )
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
