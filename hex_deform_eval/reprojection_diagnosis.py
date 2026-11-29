"""Diagnose full-clip C2 recovery from checkpoints and reprojection residuals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import DATA_ROOT, RUNS_ROOT
from .alignment_audit import compare_phasors, fit_phasor, phasor_summary
from .evaluate import load_metadata
from .known_motion_oracle import make_scene
from .trajectory_supervision import (
    MID_EXPOSURE_S,
    corrected_time,
    export_and_evaluate,
    project_differentiable,
    reprojection_loss,
)

CHECKPOINTS = (3000, 6000, 9000, 12000, 15000)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=DATA_ROOT / "w11_s1_v4_full164")
    parser.add_argument("--run", type=Path, default=RUNS_ROOT / "C2_full164")
    parser.add_argument("--out", type=Path, default=RUNS_ROOT / "reprojection_diagnosis")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    motion, offsets, scale = load_metadata(args.scene)
    fps = float(offsets["fps"])
    frames = int(motion["frame_count"])
    checkpoint_metrics = {}
    for iteration in CHECKPOINTS:
        model_path = args.run / "train_out/point_cloud" / f"iteration_{iteration}"
        if not model_path.is_dir():
            continue
        scene, gaussians, _, _ = make_scene(args.run / "resolved_config.yaml", args.scene, args.run / "train_out", iteration)
        output = args.out / f"checkpoint_{iteration}"
        output.mkdir(exist_ok=True)
        metrics = export_and_evaluate(scene, gaussians, args.scene, output)
        checkpoint_metrics[str(iteration)] = metrics
        del scene, gaussians
        torch.cuda.empty_cache()

    scene, gaussians, _, _ = make_scene(args.run / "resolved_config.yaml", args.scene, args.run / "train_out", 15000)
    labels = np.load(args.scene / "gt_segmentation.npz")["labels"] == 1
    housing_indices = torch.as_tensor(np.flatnonzero(labels), device="cuda")
    grouped = {f"cam{index:02d}": [] for index in range(1, 11)}
    for index in range(len(scene.getTrainCameras())):
        camera = scene.getTrainCameras()[index]
        if camera.frame_idx % 8 == 0:
            grouped[camera.cam_name].append(camera)

    per_camera = {}
    for name, cameras in grouped.items():
        predicted_centroids = []
        target_centroids = []
        times = []
        early_losses = []
        late_losses = []
        for camera in cameras:
            time_value = corrected_time(camera, fps, frames)
            physical_time = float(camera.physical_time) + MID_EXPOSURE_S
            selected = housing_indices
            is_housing = torch.ones(len(selected), dtype=torch.bool, device="cuda")
            time_tensor = torch.full((len(selected), 1), time_value, device="cuda")
            canonical = gaussians.get_xyz[selected]
            deformed = gaussians._deformation(
                canonical,
                gaussians._scaling[selected],
                gaussians._rotation[selected],
                gaussians._opacity[selected],
                gaussians.get_features[selected],
                time_tensor,
            )[0]
            with torch.no_grad():
                predicted_uv = project_differentiable(deformed, camera)
                axis = torch.as_tensor(motion["axis"], dtype=torch.float32, device="cuda")
                displacement = (
                    float(motion["amplitude_3d_m"])
                    * scale
                    * np.sin(2 * np.pi * float(motion["frequency_hz"]) * physical_time)
                    * axis
                )
                target_uv = project_differentiable(canonical.detach() + displacement[None, :], camera)
                loss, _, _ = reprojection_loss(
                    deformed,
                    canonical,
                    is_housing,
                    physical_time,
                    motion,
                    scale,
                    camera,
                )
            predicted_centroids.append(predicted_uv.mean(dim=0).cpu().numpy())
            target_centroids.append(target_uv.mean(dim=0).cpu().numpy())
            times.append(physical_time)
            if camera.frame_idx < frames // 2:
                early_losses.append(float(loss.cpu()))
            else:
                late_losses.append(float(loss.cpu()))

        times = np.asarray(times)
        predicted_fit = fit_phasor(np.asarray(predicted_centroids), times, float(motion["frequency_hz"]))
        target_fit = fit_phasor(np.asarray(target_centroids), times, float(motion["frequency_hz"]))
        target_summary = phasor_summary(target_fit)
        comparison = compare_phasors(predicted_fit, target_summary)
        per_camera[name] = {
            **comparison,
            "target_amplitude_px": target_summary["amplitude_px"],
            "recovered_amplitude_px": phasor_summary(predicted_fit)["amplitude_px"],
            "mean_reprojection_mse_px2": float(np.mean(early_losses + late_losses)),
            "early_reprojection_mse_px2": float(np.mean(early_losses)),
            "late_reprojection_mse_px2": float(np.mean(late_losses)),
            "frames": len(cameras),
        }

    result = {
        "checkpoint_metrics": checkpoint_metrics,
        "per_camera": per_camera,
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Full-clip C2 reprojection diagnosis",
        "",
        "## Recovery over training",
        "",
        "| Iteration | Amplitude ratio | Phase error | Direction cosine | Static leakage |",
        "|---:|---:|---:|---:|---:|",
    ]
    for iteration, metrics in checkpoint_metrics.items():
        lines.append(
            f"| {iteration} | {metrics['amplitude_ratio']:.4f} | {metrics['absolute_phase_error_deg']:.3f}° "
            f"| {metrics['direction_cosine']:.5f} | {metrics['static_leakage_ratio']:.5f} |"
        )
    lines.extend([
        "",
        "## Per-camera reprojection and trajectory recovery",
        "",
        "| Camera | Target amp px | Recovered/target | Phase error | Reprojection MSE px² | Early MSE | Late MSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, metrics in per_camera.items():
        lines.append(
            f"| {name} | {metrics['target_amplitude_px']:.4f} | {metrics['amplitude_ratio']:.4f} "
            f"| {metrics['phase_error_deg']:.3f}° | {metrics['mean_reprojection_mse_px2']:.6f} "
            f"| {metrics['early_reprojection_mse_px2']:.6f} | {metrics['late_reprojection_mse_px2']:.6f} |"
        )
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
