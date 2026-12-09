"""Render visual showcases comparing H1_u (baseline) vs H1_u + DoG vs H1_u + Sobel.

Outputs under ``hex_deform_eval/runs/filter_showcase/``:
1. ``filter_showcase_cam01_2x2.mp4``: 261-frame 2x2 side-by-side video (Raw, H1_u, DoG, Sobel)
2. ``filter_showcase_roi_crops.jpg``: High-res turbine ROI crops + 8x error maps across cam01/cam05/cam09
3. ``filter_showcase_temporal_activity.jpg``: Temporal std heatmaps (15x) over 261 frames on cam01
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_CORE_DIR = str(Path(__file__).resolve().parents[1] / "core")
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

import cv2
import numpy as np

from .background_allocation import image_array
from .known_motion_oracle import load_groups
from .roi_background import labelled_panel


ARMS = [
    ("H1_u (L1+DSSIM)", Path("/workspace/runs/turbine_r1_missing_6_undistorted_h1u-5e55e25b"), 15000),
    ("H1_u + DoG (lam=0.2)", Path("/workspace/runs/turbine_r1_missing_6_undistorted_h1u_dog-52f793ca"), 15000),
    ("H1_u + Sobel (lam=0.2)", Path("/workspace/runs/turbine_r1_missing_6_undistorted_h1u_sobel-29b53ea1"), 15000),
]


def _load_arm(run_dir: Path, scene_path: Path, iteration: int):
    import mmengine
    import torch
    from scene import GaussianModel, Scene

    bridge = run_dir / "train_default_arguments_bridge.py"
    eval_cfg = run_dir / f"eval_{iteration // 1000}k" / "eval_bridge.py"
    if not eval_cfg.is_file():
        eval_cfg.parent.mkdir(parents=True, exist_ok=True)
        txt = bridge.read_text(encoding="utf-8")
        txt = re.sub(r"'holdout_cameras'\s*:\s*\[[^\]]*\]", "'holdout_cameras': []", txt)
        eval_cfg.write_text(txt, encoding="utf-8")

    dataset, _, pipeline, hidden = load_groups(eval_cfg)
    cfg_obj = mmengine.Config.fromfile(str(eval_cfg))
    mp_cfg = cfg_obj.get("ModelParams", {})
    for k, v in mp_cfg.items():
        setattr(dataset, k, v)
    dataset.holdout_cameras = []
    dataset.source_path = str(scene_path)
    dataset.model_path = str(run_dir / "train_out")

    gaussians = GaussianModel(dataset.sh_degree, hidden)
    scene = Scene(dataset, gaussians, load_iteration=iteration)
    if mp_cfg.get("deform_roi_only") and mp_cfg.get("deform_roi_bbox"):
        gaussians._deform_roi_bbox = tuple(float(v) for v in mp_cfg["deform_roi_bbox"])

    white_bg = bool(getattr(dataset, "white_background", False))
    bg_val = 1.0 if white_bg else 0.0
    background = torch.tensor([bg_val, bg_val, bg_val], device="cuda")
    return scene, gaussians, pipeline, background


def _roi_bbox_2d(roi_dir: Path, cam_name: str, h: int, w: int, pad: int = 80) -> tuple[int, int, int, int]:
    npy = roi_dir / "roi_masks" / f"{cam_name}.npy"
    if npy.is_file():
        m = np.load(npy)
        if m.ndim == 3:
            m = m[..., 0]
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.where(m > 0.5)
        if len(ys) > 0:
            y0 = max(0, int(ys.min()) - pad)
            y1 = min(h, int(ys.max()) + pad)
            x0 = max(0, int(xs.min()) - pad)
            x1 = min(w, int(xs.max()) + pad)
            return x0, y0, x1, y1
    return 0, 0, w, h


def render_showcases(
    scene_path: Path,
    roi_dir: Path,
    out_dir: Path,
    video_cam: str = "cam01",
    fps: int = 25,
) -> None:
    import torch
    from gaussian_renderer import render

    out_dir.mkdir(parents=True, exist_ok=True)
    still_cams = ("cam01", "cam05", "cam09")

    # Storage: per arm, cam01 video frames (960x540 BGR) + still_cams frame 0 full-res BGR
    arm_video_frames: dict[str, list[np.ndarray]] = {}
    arm_stills: dict[str, dict[str, np.ndarray]] = {}
    raw_video_frames: list[np.ndarray] = []
    raw_stills: dict[str, np.ndarray] = {}

    quad_w, quad_h = 960, 540

    for arm_idx, (label, run_dir, iteration) in enumerate(ARMS):
        print(f"[showcase] Loading {label} from {run_dir.name} @{iteration}...")
        scene, gaussians, pipeline, background = _load_arm(run_dir, scene_path, iteration)
        cameras = scene.getTrainCameras()
        meta = cameras.dataset

        # Index frames for video_cam and frame 0 for still_cams
        cam_indices = [
            (int(meta.image_frame_indices[i]), i)
            for i in range(len(cameras))
            if meta.image_cam_names[i] == video_cam
        ]
        cam_indices.sort(key=lambda pair: pair[0])

        still_indices = {
            meta.image_cam_names[i]: i
            for i in range(len(cameras))
            if int(meta.image_frame_indices[i]) == 0 and meta.image_cam_names[i] in still_cams
        }

        vframes: list[np.ndarray] = []
        stills: dict[str, np.ndarray] = {}

        with torch.no_grad():
            for f_idx, ds_idx in cam_indices:
                cam = cameras[ds_idx]
                pkg = render(cam, gaussians, pipeline, background, stage="fine")
                ren_bgr = image_array(pkg["render"].clamp(0.0, 1.0))
                vframes.append(cv2.resize(ren_bgr, (quad_w, quad_h), interpolation=cv2.INTER_AREA))
                if arm_idx == 0:
                    raw_bgr = image_array(cam.original_image.cuda()[:3])
                    raw_video_frames.append(cv2.resize(raw_bgr, (quad_w, quad_h), interpolation=cv2.INTER_AREA))

            for cname, ds_idx in still_indices.items():
                cam = cameras[ds_idx]
                pkg = render(cam, gaussians, pipeline, background, stage="fine")
                stills[cname] = image_array(pkg["render"].clamp(0.0, 1.0))
                if arm_idx == 0:
                    raw_stills[cname] = image_array(cam.original_image.cuda()[:3])

        arm_video_frames[label] = vframes
        arm_stills[label] = stills

        # Free GPU memory before next model
        del scene, gaussians, background
        torch.cuda.empty_cache()

    # 1. Write 2x2 comparison MP4 (lazy-init VideoWriter from actual composed frame size)
    video_path = out_dir / f"filter_showcase_{video_cam}_2x2.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None
    labels = [a[0] for a in ARMS]
    n_frames = len(raw_video_frames)
    for fi in range(n_frames):
        p0 = labelled_panel(raw_video_frames[fi], f"Raw GT ({video_cam}, f={fi + 1:03d}/{n_frames})", (quad_w, quad_h))
        p1 = labelled_panel(arm_video_frames[labels[0]][fi], f"{labels[0]} | 24.84 dB", (quad_w, quad_h))
        p2 = labelled_panel(arm_video_frames[labels[1]][fi], f"{labels[1]} | 24.33 dB", (quad_w, quad_h))
        p3 = labelled_panel(arm_video_frames[labels[2]][fi], f"{labels[2]} | 24.35 dB", (quad_w, quad_h))
        frame_2x2 = np.vstack([np.hstack([p0, p1]), np.hstack([p2, p3])])
        if writer is None:
            fh, fw = frame_2x2.shape[:2]
            writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (fw, fh))
        writer.write(frame_2x2)
    if writer is not None:
        writer.release()
    print(f"[showcase] Wrote {video_path} ({n_frames} frames)")

    # 2. Write ROI crop + 8x error comparison contact sheet across cam01, cam05, cam09
    rows = []
    tile = (640, 480)
    for cname in still_cams:
        raw = raw_stills[cname]
        h, w = raw.shape[:2]
        x0, y0, x1, y1 = _roi_bbox_2d(roi_dir, cname, h, w, pad=60)
        raw_crop = raw[y0:y1, x0:x1]

        rgb_row = [labelled_panel(raw_crop, f"{cname} Raw ROI crop", tile)]
        err_row = [labelled_panel(np.zeros_like(raw_crop), f"{cname} 8x Abs Error ->", tile)]
        for lbl in labels:
            ren_crop = arm_stills[lbl][cname][y0:y1, x0:x1]
            diff = np.max(np.abs(raw_crop.astype(np.int16) - ren_crop.astype(np.int16)), axis=2)
            heat = cv2.applyColorMap(np.clip(diff * 8, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            mse = float(np.mean((raw_crop.astype(np.float32) / 255.0 - ren_crop.astype(np.float32) / 255.0) ** 2))
            psnr = -10.0 * np.log10(mse + 1e-12)
            rgb_row.append(labelled_panel(ren_crop, f"{lbl} ({psnr:.2f} dB)", tile))
            err_row.append(labelled_panel(heat, f"{lbl} err 8x", tile))
        rows.append(np.hstack(rgb_row))
        rows.append(np.hstack(err_row))

    crop_sheet = out_dir / "filter_showcase_roi_crops.jpg"
    cv2.imwrite(str(crop_sheet), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"[showcase] Wrote {crop_sheet}")

    # 3. Write temporal std heatmap over all 261 frames on cam01 (boosted 15x)
    def _temp_std_heat(frames: list[np.ndarray]) -> np.ndarray:
        stack = np.stack([f.astype(np.float32) for f in frames], axis=0)  # [T, H, W, 3]
        std_map = stack.std(axis=0).mean(axis=2)  # [H, W] in [0..255]
        return cv2.applyColorMap(np.clip(std_map * 15.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    t0 = labelled_panel(_temp_std_heat(raw_video_frames), f"Raw GT temporal std 15x ({video_cam})", (quad_w, quad_h))
    t1 = labelled_panel(_temp_std_heat(arm_video_frames[labels[0]]), f"{labels[0]} temporal std 15x", (quad_w, quad_h))
    t2 = labelled_panel(_temp_std_heat(arm_video_frames[labels[1]]), f"{labels[1]} temporal std 15x", (quad_w, quad_h))
    t3 = labelled_panel(_temp_std_heat(arm_video_frames[labels[2]]), f"{labels[2]} temporal std 15x", (quad_w, quad_h))
    temp_sheet = out_dir / f"filter_showcase_{video_cam}_temporal_activity.jpg"
    cv2.imwrite(str(temp_sheet), np.vstack([np.hstack([t0, t1]), np.hstack([t2, t3])]), [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"[showcase] Wrote {temp_sheet}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=Path("/workspace/data/multipleview/turbine_r1_missing_6_undistorted"))
    parser.add_argument("--roi-dir", type=Path, default=Path("/workspace/hex_deform_eval/data/turbine_r1_missing_6_undistorted_roi_v3"))
    parser.add_argument("--out", type=Path, default=Path("/workspace/hex_deform_eval/runs/filter_showcase"))
    parser.add_argument("--camera", type=str, default="cam01")
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()
    render_showcases(args.scene, args.roi_dir, args.out, video_cam=args.camera, fps=args.fps)


if __name__ == "__main__":
    main()
