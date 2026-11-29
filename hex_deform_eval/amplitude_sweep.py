"""Measure instantaneous known-motion image loss across GT amplitude multipliers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from . import DATA_ROOT, RUNS_ROOT
from .evaluate import load_metadata
from .known_motion_oracle import DEFAULT_CONFIG, camera_mask, housing_membership, make_scene, render_known

AMPLITUDES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
EXPOSURE_OFFSETS_S = (-0.004, -0.002, 0.0, 0.002, 0.004)
PREVIEW_CAMERAS = {"cam03", "cam04", "cam07", "cam10"}


def render_observation(*args, exposure: bool, **kwargs):
    offsets = EXPOSURE_OFFSETS_S if exposure else (0.0,)
    physical_time = args[5]
    images = []
    for offset in offsets:
        call_args = list(args)
        call_args[5] = physical_time + offset
        images.append(render_known(*call_args, **kwargs))
    return torch.stack(images).mean(dim=0)


def split_regions(mask: torch.Tensor) -> dict[str, torch.Tensor]:
    housing = mask.unsqueeze(0).unsqueeze(0).to(torch.float32)
    interior = -F.max_pool2d(-housing, kernel_size=5, stride=1, padding=2)
    interior = (interior > 0.5).squeeze(0).squeeze(0)
    return {
        "housing": mask,
        "interior": interior,
        "silhouette": mask & ~interior,
        "background": ~mask,
    }


def metrics(render: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    difference = torch.abs(render - target)
    result = {}
    for name, region in split_regions(mask).items():
        expanded = region.unsqueeze(0).expand_as(difference)
        result[f"{name}_l1"] = float(difference[expanded].mean().detach().cpu())
    mse = torch.mean((render - target) ** 2)
    result["full_psnr"] = float((-10.0 * torch.log10(mse + 1e-12)).detach().cpu())
    return result


def mean_records(records: list[dict], keys: list[str]) -> dict[str, float]:
    return {key: float(np.mean([record[key] for record in records])) for key in keys}


def write_report(result: dict, output: Path) -> None:
    motion = result["motion"]
    high_signal = {
        name for name, amplitude in motion["per_camera_projected_amplitudes_px"].items() if amplitude >= 0.45
    }
    lines = [
        f"# {result['observation_model']} known-motion amplitude sweep",
        "",
        "| Camera | Projected px | Best amplitude | Housing L1 at zero | Housing L1 at GT | GT/zero | Loss range/mean |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for camera, summary in sorted(result["per_camera"].items()):
        zero = summary["amplitudes"]["0.0"]["housing_l1"]
        full = summary["amplitudes"]["1.0"]["housing_l1"]
        lines.append(
            f"| {camera} | {motion['per_camera_projected_amplitudes_px'][camera]:.3f} "
            f"| {summary['best_amplitude_housing']:.2f} | {zero:.8f} | {full:.8f} "
            f"| {full / zero:.5f} | {summary['housing_range_over_mean']:.5f} |"
        )
    lines.extend(["", "## Aggregate", ""])
    for label, cameras in (("High-signal", high_signal), ("All", set(result["per_camera"]))):
        lines.append(f"- {label} cameras: {', '.join(sorted(cameras))}")
        for amplitude in AMPLITUDES:
            values = [
                result["per_camera"][camera]["amplitudes"][str(amplitude)]["housing_l1"]
                for camera in cameras
            ]
            lines.append(f"  - {amplitude:.2f}x GT housing L1: {np.mean(values):.8f}")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=DATA_ROOT / "w11_s1_v4_short20")
    parser.add_argument("--checkpoint", type=Path, default=RUNS_ROOT / "known_motion_train15k_seed0/train_out")
    parser.add_argument("--exposure", action="store_true")
    parser.add_argument("--time-offset-s", type=float, default=0.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        if args.time_offset_s:
            args.out = RUNS_ROOT / f"amplitude_sweep_time_offset_{args.time_offset_s * 1000:g}ms"
        else:
            args.out = RUNS_ROOT / ("amplitude_sweep_exposure" if args.exposure else "amplitude_sweep_instant")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    scene, gaussians, _, pipeline = make_scene(DEFAULT_CONFIG, args.scene, args.checkpoint, 15000)
    motion, _, scale = load_metadata(args.scene)
    housing = housing_membership(gaussians, args.scene)
    background = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    metric_keys = ["housing_l1", "interior_l1", "silhouette_l1", "background_l1", "full_psnr"]
    result = {
        "observation_model": (
            ("Five-sample 10 ms exposure-integrated" if args.exposure else "Instantaneous mid-exposure")
            + f"; additional physical-time offset {args.time_offset_s * 1000:g} ms"
        ),
        "motion": motion,
        "amplitudes": {},
        "per_camera": {},
    }
    previews = {}

    for amplitude in AMPLITUDES:
        records = []
        for index in range(len(scene.getTrainCameras())):
            camera = scene.getTrainCameras()[index]
            target = camera.original_image.cuda()[:3]
            mask = camera_mask(args.scene, camera)
            with torch.no_grad():
                image = render_observation(
                    camera,
                    gaussians,
                    pipeline,
                    background,
                    housing,
                    float(camera.physical_time) + args.time_offset_s,
                    motion,
                    scale,
                    amplitude,
                    exposure=args.exposure,
                )
            record = metrics(image, target, mask)
            record.update({"camera": camera.cam_name, "frame": int(camera.frame_idx) + 1})
            records.append(record)
            if camera.cam_name in PREVIEW_CAMERAS and camera.frame_idx == 9:
                rendered = (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                previews[(camera.cam_name, amplitude)] = Image.fromarray(rendered)
                previews[(camera.cam_name, "input")] = Image.fromarray(
                    (target.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                )
        result["amplitudes"][str(amplitude)] = {"mean": mean_records(records, metric_keys), "records": records}
        (args.out / "partial.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"amplitude": amplitude, "mean": result["amplitudes"][str(amplitude)]["mean"]}), flush=True)

    for camera_index in range(1, 11):
        camera = f"cam{camera_index:02d}"
        amplitude_records = {}
        for amplitude in AMPLITUDES:
            selected = [record for record in result["amplitudes"][str(amplitude)]["records"] if record["camera"] == camera]
            amplitude_records[str(amplitude)] = mean_records(selected, metric_keys)
        housing_losses = [amplitude_records[str(amplitude)]["housing_l1"] for amplitude in AMPLITUDES]
        best = AMPLITUDES[int(np.argmin(housing_losses))]
        result["per_camera"][camera] = {
            "amplitudes": amplitude_records,
            "best_amplitude_housing": float(best),
            "best_amplitude_interior": float(AMPLITUDES[int(np.argmin([amplitude_records[str(a)]["interior_l1"] for a in AMPLITUDES]))]),
            "best_amplitude_silhouette": float(AMPLITUDES[int(np.argmin([amplitude_records[str(a)]["silhouette_l1"] for a in AMPLITUDES]))]),
            "housing_range_over_mean": float((max(housing_losses) - min(housing_losses)) / np.mean(housing_losses)),
        }

    for camera in sorted(PREVIEW_CAMERAS):
        labels = ["input"] + list(AMPLITUDES)
        sheet = Image.new("RGB", (640 * len(labels), 390), "white")
        for index, label in enumerate(labels):
            image = previews[(camera, label)].convert("RGB").resize((640, 360))
            sheet.paste(image, (index * 640, 30))
            ImageDraw.Draw(sheet).text((index * 640 + 10, 8), str(label), fill="black")
        destination = args.out / "previews"
        destination.mkdir(parents=True, exist_ok=True)
        sheet.save(destination / f"{camera}_amplitudes.png")

    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (args.out / "partial.json").unlink()
    write_report(result, args.out)
    print(json.dumps({"per_camera": result["per_camera"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
