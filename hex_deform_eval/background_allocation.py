"""Evaluate raw-scene regional fit and projected Gaussian allocation for ROI experiments."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

from .known_motion_oracle import make_scene
from .roi_background import file_sha256, frame_paths, labelled_panel


def project_points(xyz: np.ndarray, projection: np.ndarray, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    xyz = np.asarray(xyz, dtype=np.float64)
    projection = np.asarray(projection, dtype=np.float64)
    homogeneous = np.concatenate([xyz, np.ones((len(xyz), 1))], axis=1)
    clip = homogeneous @ projection
    depth = clip[:, 3]
    safe_depth = np.where(np.abs(depth) > 1e-12, depth, 1e-12)
    ndc = clip[:, :2] / safe_depth[:, None]
    uv = (ndc * 0.5 + 0.5) * np.asarray([shape[1], shape[0]])
    visible = (depth > 0) & np.isfinite(uv).all(axis=1)
    visible &= (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
    return {"uv": uv, "depth": depth, "visible": visible}


def projected_roi_votes(xyz: np.ndarray, cameras: list, roi_root: Path) -> dict:
    votes = np.zeros(len(xyz), dtype=np.int32)
    visibility = np.zeros(len(xyz), dtype=np.int32)
    records = []
    for camera, roi_path in cameras:
        roi = np.load(roi_path) > 0
        projected = project_points(xyz, camera.full_proj_transform.detach().cpu().numpy(), roi.shape)
        visible = projected["visible"]
        uv = projected["uv"]
        indices = np.nonzero(visible)[0]
        rounded = np.rint(uv[indices]).astype(np.int64)
        rounded[:, 0] = np.clip(rounded[:, 0], 0, roi.shape[1] - 1)
        rounded[:, 1] = np.clip(rounded[:, 1], 0, roi.shape[0] - 1)
        inside = roi[rounded[:, 1], rounded[:, 0]]
        visibility[indices] += 1
        votes[indices[inside]] += 1
        records.append({
            "camera": camera.cam_name,
            "visible_gaussians": int(len(indices)),
            "roi_gaussians": int(inside.sum()),
            "background_gaussians": int((~inside).sum()),
            "roi_share": float(inside.mean()) if len(indices) else None,
        })
    return {"votes": votes, "visibility": visibility, "records": records}


def distribution(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    return {
        "min": float(values.min()),
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def allocation_summary(gaussians, scene, roi_root: Path) -> dict:
    xyz = gaussians.get_xyz.detach().cpu().numpy()
    opacity = gaussians.get_opacity.detach().cpu().numpy().reshape(-1)
    scales = gaussians.get_scaling.detach().cpu().numpy().max(axis=1)
    cameras = []
    train_cameras = scene.getTrainCameras()
    metadata = train_cameras.dataset
    for index, frame_index in enumerate(metadata.image_frame_indices):
        if frame_index == 0:
            camera = train_cameras[index]
            cameras.append((camera, roi_root / "roi_masks" / f"{camera.cam_name}.npy"))
    projected = projected_roi_votes(xyz, cameras, roi_root)
    multiple = projected["visibility"] >= 2
    roi = multiple & (projected["votes"] >= 2) & (projected["votes"] >= projected["visibility"] / 2)
    static = multiple & ~roi
    return {
        "definition": "Projected center ownership; no occlusion-aware semantic assignment. ROI requires >=2 views and >=50% ROI votes.",
        "gaussian_count": int(len(xyz)),
        "cameras": projected["records"],
        "multi_view": {
            "visible_in_at_least_two_views": int(multiple.sum()),
            "roi_count": int(roi.sum()),
            "background_count": int(static.sum()),
            "roi_share": float(roi.sum() / max(multiple.sum(), 1)),
            "roi_opacity": distribution(opacity[roi]),
            "background_opacity": distribution(opacity[static]),
            "roi_max_scale": distribution(scales[roi]),
            "background_max_scale": distribution(scales[static]),
        },
    }


def ssim_map(render, target):
    import torch.nn.functional as F
    from utils.loss_utils import create_window

    channel = render.size(1)
    window = create_window(11, channel).to(device=render.device, dtype=render.dtype)
    padding = 11 // 2
    mu1 = F.conv2d(render, window, padding=padding, groups=channel)
    mu2 = F.conv2d(target, window, padding=padding, groups=channel)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(render * render, window, padding=padding, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=padding, groups=channel) - mu2_sq
    sigma12 = F.conv2d(render * target, window, padding=padding, groups=channel) - mu1_mu2
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    return ((2 * mu1_mu2 + c1) * (sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))


def regional_metrics(render, target, roi: np.ndarray):
    import torch

    roi_tensor = torch.as_tensor(roi, device=render.device, dtype=torch.bool)[None, None]
    difference = render - target
    result = {}
    for name, selection in (("roi", roi_tensor), ("background", ~roi_tensor), ("full", torch.ones_like(roi_tensor))):
        selected = selection[0].expand_as(difference)
        result[f"{name}_l1"] = float(difference.abs()[selected].mean().detach().cpu())
        mse = (difference.square()[selected]).mean()
        result[f"{name}_psnr"] = float((-10 * torch.log10(mse + 1e-12)).detach().cpu())
    ssim_values = ssim_map(render[None], target[None])
    for name, selection in (("roi", roi_tensor), ("background", ~roi_tensor), ("full", torch.ones_like(roi_tensor))):
        selected = selection.expand_as(ssim_values)
        result[f"{name}_ssim"] = float(ssim_values[selected].mean().detach().cpu())
    return result


def image_array(image) -> np.ndarray:
    return (image.clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)[..., ::-1]


def save_render_preview(path: Path, raw: np.ndarray, rendered: np.ndarray, roi: np.ndarray) -> None:
    difference = np.max(np.abs(raw.astype(np.int16) - rendered.astype(np.int16)), axis=2)
    heat = cv2.applyColorMap(np.clip(difference * 8, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    mask_heat = cv2.applyColorMap((roi * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    panels = [
        labelled_panel(raw, "Raw reference", (1280, 720)),
        labelled_panel(rendered, "Checkpoint-reloaded raw-scene render", (1280, 720)),
        labelled_panel(heat, "Absolute error (display gain 8x)", (1280, 720)),
        labelled_panel(mask_heat, "Evaluation ROI", (1280, 720)),
    ]
    cv2.imwrite(str(path), np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])]))


def training_wall_time(model: Path) -> float | None:
    candidates = [model.parent / "train.log", model.parent / "logs" / "train.log"]
    for path in candidates:
        if not path.is_file():
            continue
        matches = re.findall(r"/15000 \[(\d+):(\d+)<", path.read_text(encoding="utf-8"))
        if matches:
            minutes, seconds = matches[-1]
            return float(int(minutes) * 60 + int(seconds))
    return None


def evaluate_model(
    name: str,
    config: Path,
    model: Path,
    iteration: int,
    scene_path: Path,
    roi_root: Path,
    output: Path,
    frame_stride: int,
    baseline: Path | None,
) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    (output / "previews").mkdir(parents=True, exist_ok=True)
    scene, gaussians, _, pipeline = make_scene(config, scene_path, model, iteration)
    allocation = allocation_summary(gaussians, scene, roi_root)
    import torch
    from gaussian_renderer import render

    background = torch.tensor([1.0, 1.0, 1.0], device="cuda")
    cameras = scene.getTrainCameras()
    metadata = cameras.dataset
    records = []
    video_writer = None
    video_frames = 0
    offsets = json.loads((scene_path / "offsets.json").read_text(encoding="utf-8"))
    with torch.no_grad():
        for index in range(len(cameras)):
            camera_name = metadata.image_cam_names[index]
            frame_index = metadata.image_frame_indices[index]
            if camera_name != "cam01" and frame_index % frame_stride != 0 and frame_index != 260:
                continue
            camera = cameras[index]
            if len(records) % 50 == 0:
                print(f"[Eval] {name} records={len(records)} next={camera_name} frame={frame_index + 1}", flush=True)
            package = render(camera, gaussians, pipeline, background, stage="fine")
            rendered = package["render"]
            target = camera.original_image.cuda()[:3]
            roi = np.load(roi_root / "roi_masks" / f"{camera.cam_name}.npy") > 0
            record = {
                "camera": camera.cam_name,
                "frame_zero_based": int(camera.frame_idx),
                "physical_time_s": float(camera.physical_time),
                **regional_metrics(rendered, target, roi),
            }
            records.append(record)
            if camera.cam_name == "cam01":
                raw = image_array(target)
                rendered_array = image_array(rendered)
                if video_writer is None:
                    video_writer = cv2.VideoWriter(
                        str(output / "previews" / "cam01_raw_vs_render.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        float(offsets["fps"]),
                        (1280, 402),
                    )
                    if not video_writer.isOpened():
                        raise RuntimeError("Could not create render comparison video")
                video_writer.write(np.hstack([
                    labelled_panel(raw, "Raw", (640, 360)),
                    labelled_panel(rendered_array, f"{name} render", (640, 360)),
                ]))
                video_frames += 1
                if camera.frame_idx in {0, 130, 260}:
                    save_render_preview(
                        output / "previews" / f"cam01_frame_{camera.frame_idx + 1:05d}.jpg",
                        raw,
                        rendered_array,
                        roi,
                    )
            elif camera.frame_idx in {0, 130, 260}:
                save_render_preview(
                    output / "previews" / f"{camera.cam_name}_frame_{camera.frame_idx + 1:05d}.jpg",
                    image_array(target),
                    image_array(rendered),
                    roi,
                )
    if video_writer is not None:
        video_writer.release()
    metric_names = [key for key in records[0] if key.endswith(("_l1", "_psnr", "_ssim"))]
    summary = {
        "frames_evaluated": len(records),
        "video_frames": video_frames,
        "mean": {key: float(np.mean([record[key] for record in records])) for key in metric_names},
        "per_camera": {
            camera: {
                key: float(np.mean([record[key] for record in records if record["camera"] == camera]))
                for key in metric_names
            }
            for camera in sorted({record["camera"] for record in records})
        },
    }
    result = {
        "name": name,
        "config": str(config),
        "config_sha256": file_sha256(config),
        "model": str(model),
        "iteration": iteration,
        "scene": str(scene_path),
        "roi_root": str(roi_root),
        "evaluation": "Original raw frames at corrected camera times; train/test split is diagnostic, not independent holdout",
        "allocation": allocation,
        "training_wall_time_s": training_wall_time(model),
        "summary": summary,
        "records": records,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_report(output / "report.md", result, baseline)
    return result


def write_report(path: Path, result: dict, baseline_path: Path | None = None) -> None:
    lines = [
        f"# {result['name']} — raw-scene and Gaussian-allocation evaluation",
        "",
        result["evaluation"],
        "",
        f"- Gaussians: **{result['allocation']['gaussian_count']:,}**",
        f"- Multi-view projected ROI share: **{result['allocation']['multi_view']['roi_share']:.4%}**",
        f"- Raw full-frame L1: **{result['summary']['mean']['full_l1']:.8f}**",
        f"- Raw ROI L1: **{result['summary']['mean']['roi_l1']:.8f}**",
        f"- Raw background L1: **{result['summary']['mean']['background_l1']:.8f}**",
        f"- Raw full-frame PSNR: **{result['summary']['mean']['full_psnr']:.4f} dB**",
        f"- Raw full-frame SSIM: **{result['summary']['mean']['full_ssim']:.6f}**",
        "",
        "Projected ownership is not occlusion-aware semantic labeling. Physical motion recovery is not established by these image metrics.",
    ]
    if baseline_path is not None:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        lines.extend([
            "",
            "## Baseline comparison",
            "",
            "| Metric | Baseline | Current | Delta |",
            "|---|---:|---:|---:|",
        ])
        comparisons = [
            ("Gaussian count", baseline["allocation"]["gaussian_count"], result["allocation"]["gaussian_count"]),
            ("Multi-view ROI share", baseline["allocation"]["multi_view"]["roi_share"], result["allocation"]["multi_view"]["roi_share"]),
            ("Raw full L1", baseline["summary"]["mean"]["full_l1"], result["summary"]["mean"]["full_l1"]),
            ("Raw ROI L1", baseline["summary"]["mean"]["roi_l1"], result["summary"]["mean"]["roi_l1"]),
            ("Raw background L1", baseline["summary"]["mean"]["background_l1"], result["summary"]["mean"]["background_l1"]),
            ("Raw full PSNR", baseline["summary"]["mean"]["full_psnr"], result["summary"]["mean"]["full_psnr"]),
            ("Raw full SSIM", baseline["summary"]["mean"]["full_ssim"], result["summary"]["mean"]["full_ssim"]),
        ]
        for label, before, after in comparisons:
            lines.append(f"| {label} | {before:.8g} | {after:.8g} | {after - before:+.8g} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=15000)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--roi", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frame-stride", type=int, default=10)
    parser.add_argument("--baseline", type=Path, default=None)
    args = parser.parse_args()
    if args.frame_stride < 1:
        raise ValueError("frame_stride must be positive")
    evaluate_model(
        args.name,
        args.config,
        args.model,
        args.iteration,
        args.scene,
        args.roi,
        args.out,
        args.frame_stride,
        args.baseline,
    )


if __name__ == "__main__":
    main()
