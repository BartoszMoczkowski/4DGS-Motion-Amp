"""Evaluate static undistorted 3DGS sanity checkpoint inside the CUDA container."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

from .background_allocation import distribution, image_array, ssim_map
from .known_motion_oracle import load_groups, make_scene
from .roi_background import labelled_panel


def _training_wall_time(model: Path, iteration: int) -> float | None:
    for path in (model.parent / "train.log", model.parent / "logs" / "train.log"):
        if not path.is_file():
            continue
        matches = re.findall(rf"/{iteration} \[(\d+):(\d+)<", path.read_text(encoding="utf-8"))
        if matches:
            minutes, seconds = matches[-1]
            return float(int(minutes) * 60 + int(seconds))
    return None


def _save_sheet(
    path: Path,
    raw: np.ndarray,
    rendered: np.ndarray,
    cam_name: str,
    iteration: int,
    psnr_val: float,
    ssim_val: float,
) -> None:
    diff = np.max(np.abs(raw.astype(np.int16) - rendered.astype(np.int16)), axis=2)
    heat = cv2.applyColorMap(np.clip(diff * 8, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    panels = [
        labelled_panel(raw, f"{cam_name} undistorted raw (f1)", (1280, 720)),
        labelled_panel(rendered, f"Static 3DGS @{iteration // 1000}k (PSNR={psnr_val:.2f}dB SSIM={ssim_val:.3f})", (1280, 720)),
        labelled_panel(heat, "Absolute error (display gain 8x)", (1280, 720)),
    ]
    cv2.imwrite(str(path), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 94])


def evaluate_static_sanity(
    config: Path,
    model: Path,
    scene_path: Path,
    iteration: int,
    out: Path,
    frame_indices: tuple[int, ...] = (0, 130, 260),
) -> dict:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {out}")
    (out / "previews").mkdir(parents=True, exist_ok=True)

    scene, gaussians, _, pipeline = make_scene(config, scene_path, model, iteration)
    import torch
    from gaussian_renderer import render

    opacity = gaussians.get_opacity.detach().cpu().numpy().reshape(-1)
    max_scale = gaussians.get_scaling.detach().cpu().numpy().max(axis=1)
    pop_stats = {
        "gaussian_count": int(len(opacity)),
        "opacity": distribution(opacity),
        "max_scale": distribution(max_scale),
    }

    dataset, _, _, _ = load_groups(config)
    white_bg = bool(getattr(dataset, "white_background", False))
    bg_val = 1.0 if white_bg else 0.0
    background = torch.tensor([bg_val, bg_val, bg_val], device="cuda")
    cameras = scene.getTrainCameras()
    metadata = cameras.dataset
    eval_frames = set(frame_indices)
    preview_cams = {"cam01", "cam05", "cam09"}
    records = []

    with torch.no_grad():
        for index in range(len(cameras)):
            frame_idx = int(metadata.image_frame_indices[index])
            if frame_idx not in eval_frames:
                continue
            camera = cameras[index]
            pkg = render(camera, gaussians, pipeline, background, stage="fine")
            rendered = pkg["render"].clamp(0.0, 1.0)
            target = camera.original_image.cuda()[:3]
            diff = rendered - target
            l1_val = float(diff.abs().mean().detach().cpu())
            mse_val = float(diff.square().mean().detach().cpu())
            psnr_val = float(-10.0 * np.log10(mse_val + 1e-12))
            ssim_val = float(ssim_map(rendered[None], target[None]).mean().detach().cpu())
            records.append(
                {
                    "camera": camera.cam_name,
                    "frame_zero_based": frame_idx,
                    "physical_time_s": float(camera.physical_time),
                    "full_l1": l1_val,
                    "full_psnr": psnr_val,
                    "full_ssim": ssim_val,
                }
            )
            if frame_idx == 0 and camera.cam_name in preview_cams:
                _save_sheet(
                    out / "previews" / f"{camera.cam_name}_frame_00001.jpg",
                    image_array(target),
                    image_array(rendered),
                    camera.cam_name,
                    iteration,
                    psnr_val,
                    ssim_val,
                )

    per_camera = {
        cam: {
            "full_l1": float(np.mean([r["full_l1"] for r in records if r["camera"] == cam])),
            "full_psnr": float(np.mean([r["full_psnr"] for r in records if r["camera"] == cam])),
            "full_ssim": float(np.mean([r["full_ssim"] for r in records if r["camera"] == cam])),
        }
        for cam in sorted({r["camera"] for r in records})
    }
    summary = {
        "config": str(config),
        "model": str(model),
        "scene": str(scene_path),
        "iteration": iteration,
        "white_background": white_bg,
        "frames_evaluated": len(records),
        "training_wall_time_s": _training_wall_time(model, iteration),
        "population": pop_stats,
        "mean": {
            "full_l1": float(np.mean([r["full_l1"] for r in records])),
            "full_psnr": float(np.mean([r["full_psnr"] for r in records])),
            "full_ssim": float(np.mean([r["full_ssim"] for r in records])),
        },
        "per_camera": per_camera,
        "records": records,
    }
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=7000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = evaluate_static_sanity(args.config, args.model, args.scene, args.iteration, args.out)
    print(json.dumps({
        "frames_evaluated": summary["frames_evaluated"],
        "population": summary["population"],
        "mean": summary["mean"],
        "training_wall_time_s": summary["training_wall_time_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
