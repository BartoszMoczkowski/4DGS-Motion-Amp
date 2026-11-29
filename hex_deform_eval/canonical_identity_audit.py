"""Audit canonical identity drift and housing-pixel ownership by GT label."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from . import DATA_ROOT, RUNS_ROOT
from .evaluate import load_metadata
from .known_motion_oracle import (
    DEFAULT_CONFIG,
    camera_mask,
    image_metrics,
    make_scene,
    render_observation,
)

CASES = ("full", "housing_only", "without_housing")
AMPLITUDES = (0.0, 1.0)


def distribution(values: np.ndarray) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in zip(
            ("min", "p50", "p90", "p99", "max", "mean"),
            (*np.quantile(values, (0.0, 0.5, 0.9, 0.99, 1.0)), values.mean()),
        )
    }


def projected_footprints(points: np.ndarray, scales: np.ndarray, camera) -> dict:
    hom = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    projection = camera.full_proj_transform.detach().cpu().numpy()
    clip = hom @ projection
    depth = clip[:, 3]
    ndc = clip[:, :2] / clip[:, 3:4]
    uv = (ndc * 0.5 + 0.5) * np.array([camera.image_width, camera.image_height])
    visible = (
        (depth > 0)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < camera.image_width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < camera.image_height)
    )
    focal = camera.image_width / (2 * np.tan(float(camera.FoVx) / 2))
    footprint = scales.max(axis=1) * focal / np.maximum(depth, 1e-9)
    return {
        "visible_fraction": float(visible.mean()),
        "visible_count": int(visible.sum()),
        "footprint_px": distribution(footprint[visible]) if visible.any() else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=DATA_ROOT / "w11_s1_v4_short20")
    parser.add_argument("--model", type=Path, default=RUNS_ROOT / "known_motion_corrected15k_seed0/train_out")
    parser.add_argument("--iteration", type=int, default=12000)
    parser.add_argument("--out", type=Path, default=RUNS_ROOT / "canonical_identity_audit")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    scene, gaussians, _, pipeline = make_scene(DEFAULT_CONFIG, args.scene, args.model, args.iteration)
    motion, _, scene_scale = load_metadata(args.scene)
    segmentation = np.load(args.scene / "gt_segmentation.npz")
    initial = segmentation["points"].astype(np.float64)
    labels = segmentation["labels"] == 1
    current = gaussians.get_xyz.detach().cpu().numpy().astype(np.float64)
    scales = gaussians.get_scaling.detach().cpu().numpy()
    opacity = gaussians.get_opacity.detach().cpu().numpy().reshape(-1)
    displacement = np.linalg.norm(current - initial, axis=1) / scene_scale * 1000.0

    result = {
        "iteration": args.iteration,
        "population": len(current),
        "canonical": {},
        "footprints": {},
        "records": [],
        "per_camera": {},
    }
    for name, mask in (("housing", labels), ("static", ~labels)):
        result["canonical"][name] = {
            "count": int(mask.sum()),
            "displacement_mm": distribution(displacement[mask]),
            "scale_scene_units": distribution(scales[mask].max(axis=1)),
            "opacity": distribution(opacity[mask]),
            "opacity_above_0_5_fraction": float(np.mean(opacity[mask] > 0.5)),
        }

    background = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    labels_torch = torch.as_tensor(labels, device="cuda")
    raw_opacity = gaussians._opacity.detach().clone()
    hidden = torch.full_like(raw_opacity, -1e4)
    opacity_cases = {
        "full": None,
        "housing_only": torch.where(labels_torch[:, None], raw_opacity, hidden),
        "without_housing": torch.where(labels_torch[:, None], hidden, raw_opacity),
    }
    preview_images = {}

    for index in range(len(scene.getTrainCameras())):
        camera = scene.getTrainCameras()[index]
        if camera.frame_idx != 9:
            continue
        for name, mask in (("housing", labels), ("static", ~labels)):
            result["footprints"].setdefault(name, []).append(
                projected_footprints(current[mask], scales[mask], camera)
            )

    for index in range(len(scene.getTrainCameras())):
        camera = scene.getTrainCameras()[index]
        if camera.frame_idx not in {0, 9, 19}:
            continue
        target = camera.original_image.cuda()[:3]
        mask = camera_mask(args.scene, camera)
        for case in CASES:
            for amplitude in AMPLITUDES:
                with torch.no_grad():
                    image = render_observation(
                        camera,
                        gaussians,
                        pipeline,
                        background,
                        labels_torch,
                        float(camera.physical_time) + 0.005,
                        motion,
                        scene_scale,
                        amplitude,
                        True,
                        opacity_cases[case],
                    )
                record = image_metrics(image, target, mask)
                record.update({"camera": camera.cam_name, "frame": int(camera.frame_idx) + 1, "case": case, "amplitude": amplitude})
                result["records"].append(record)
                if camera.frame_idx == 9:
                    preview_images[(camera.cam_name, case, amplitude)] = Image.fromarray(
                        (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    )
                    if case == "full" and amplitude == 0.0:
                        preview_images[(camera.cam_name, "input", -1.0)] = Image.fromarray(
                            (target.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                        )

    for camera_index in range(1, 11):
        camera = f"cam{camera_index:02d}"
        records = [record for record in result["records"] if record["camera"] == camera]
        summary = {}
        for case in CASES:
            for amplitude in AMPLITUDES:
                selected = [record for record in records if record["case"] == case and record["amplitude"] == amplitude]
                summary[f"{case}_{amplitude:g}"] = {
                    key: float(np.mean([record[key] for record in selected]))
                    for key in ("housing_l1", "background_l1", "full_l1", "full_psnr")
                }
        base = summary["full_1"]["housing_l1"]
        summary["housing_only_over_full_housing_l1"] = summary["housing_only_1"]["housing_l1"] / base
        summary["without_housing_over_full_housing_l1"] = summary["without_housing_1"]["housing_l1"] / base
        summary["full_gt_over_zero_housing_l1"] = summary["full_1"]["housing_l1"] / summary["full_0"]["housing_l1"]
        result["per_camera"][camera] = summary

        tiles = [("input", preview_images[(camera, "input", -1.0)])]
        for case in CASES:
            for amplitude in AMPLITUDES:
                tiles.append((f"{case} {amplitude:g}x", preview_images[(camera, case, amplitude)]))
        sheet = Image.new("RGB", (640 * len(tiles), 390), "white")
        for tile_index, (label, image) in enumerate(tiles):
            sheet.paste(image.convert("RGB").resize((640, 360)), (tile_index * 640, 30))
            ImageDraw.Draw(sheet).text((tile_index * 640 + 10, 8), label, fill="black")
        destination = args.out / "previews"
        destination.mkdir(parents=True, exist_ok=True)
        sheet.save(destination / f"{camera}_ownership.png")

    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Canonical identity and housing ownership audit",
        "",
        "## Canonical drift",
        "",
    ]
    for name in ("housing", "static"):
        canonical = result["canonical"][name]
        lines.append(
            f"- {name}: displacement p50/p99/max mm = {canonical['displacement_mm']['p50']:.3f}/"
            f"{canonical['displacement_mm']['p99']:.3f}/{canonical['displacement_mm']['max']:.3f}; "
            f"scale p99 = {canonical['scale_scene_units']['p99']:.3f}; "
            f"opacity >0.5 = {canonical['opacity_above_0_5_fraction']:.3f}"
        )
    lines.extend([
        "",
        "| Camera | Housing-only/full housing L1 | Without-housing/full housing L1 | GT/zero housing L1 |",
        "|---|---:|---:|---:|",
    ])
    for camera, summary in result["per_camera"].items():
        lines.append(
            f"| {camera} | {summary['housing_only_over_full_housing_l1']:.3f} "
            f"| {summary['without_housing_over_full_housing_l1']:.3f} "
            f"| {summary['full_gt_over_zero_housing_l1']:.3f} |"
        )
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"canonical": result["canonical"], "per_camera": result["per_camera"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
