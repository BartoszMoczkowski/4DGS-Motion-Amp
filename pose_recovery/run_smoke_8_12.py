"""Phase 1 feasibility smoke test for standalone 6-DoF pose recovery on 8_12 motion scenes.

Modes:
- ``synthetic``: Self-consistency sanity check using the frozen 8_12 foreground
  + frozen 8_12 background rendered at known rigid offsets, verifying that
  6-DoF optimization converges and visually snaps back onto the target.
- ``real``: Tracks sampled real multi-view frames from an undistorted 8_12
  motion scene (e.g. ``8_12_turbine_motion_rotation_undistorted`` or
  ``8_12_turbine_motion_translate_2_undistorted``) using automatic background-
  subtraction silhouettes + ROI-masked RGB, saving before/after/residual contact
  sheets, loss curves, and recovered 6-DoF trajectories.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from pose_recovery.cameras import (
    CameraView,
    estimate_fg_mask_from_bg_diff,
    load_colmap_cameras,
    load_frame_rgb,
)
from pose_recovery.gaussian_object import FrozenBackground, FrozenGaussianObject
from pose_recovery.optimizer import RefinementConfig, refine_pose
from pose_recovery.renderer import render_pose_rgb, render_pose_silhouette, render_static_bg_rgb
from pose_recovery.se3 import PoseSE3, pose_error


def _tensor_to_uint8(img_chw: torch.Tensor) -> np.ndarray:
    arr = img_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (arr * 255.0).round().astype(np.uint8)


def _save_contact_sheet(
    out_path: Path,
    cameras: Sequence[CameraView],
    init_rgbs: Dict[str, torch.Tensor],
    rec_rgbs: Dict[str, torch.Tensor],
    gt_rgbs: Dict[str, torch.Tensor],
    gt_masks: Dict[str, torch.Tensor],
    rec_masks: Dict[str, torch.Tensor],
    title: str,
    max_cams: int = 4,
) -> None:
    cams_show = list(cameras)[:max_cams]
    nrows = len(cams_show)
    fig, axes = plt.subplots(nrows, 5, figsize=(20, 3.2 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Target Obs", "Initial Render", "Recovered Render", "|Recovered - Target| x3", "Silhouette (G=Tgt, R=Rec)"]
    for r, cam in enumerate(cams_show):
        name = cam.cam_name
        gt = _tensor_to_uint8(gt_rgbs[name])
        ini = _tensor_to_uint8(init_rgbs[name])
        rec = _tensor_to_uint8(rec_rgbs[name])
        diff = _tensor_to_uint8((rec_rgbs[name] - gt_rgbs[name]).abs() * 3.0)

        m_gt = gt_masks[name].detach().cpu().squeeze(0).clamp(0, 1).numpy()
        m_rec = rec_masks[name].detach().cpu().squeeze(0).clamp(0, 1).numpy()
        ov = np.zeros((m_gt.shape[0], m_gt.shape[1], 3), dtype=np.float32)
        ov[..., 0] = m_rec
        ov[..., 1] = m_gt
        ov_u8 = (ov * 255.0).round().astype(np.uint8)

        imgs = [gt, ini, rec, diff, ov_u8]
        for c, im in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(im)
            ax.axis("off")
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10)
            if c == 0:
                ax.set_ylabel(name, fontsize=10)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _save_loss_plot(out_path: Path, loss_hist: List[float], mask_hist: List[float], rgb_hist: List[float], stage_bounds: List[int], title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = np.arange(len(loss_hist))
    ax.plot(xs, loss_hist, label="Total", linewidth=2)
    ax.plot(xs, mask_hist, label="Silhouette+DT", linestyle="--")
    ax.plot(xs, rgb_hist, label="RGB", linestyle=":")
    for b in stage_bounds[1:]:
        ax.axvline(b, color="gray", linestyle="-.", alpha=0.6)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _find_latest_ply(run_dir: Path) -> Path:
    pc_dir = run_dir / "train_out" / "point_cloud"
    iters = sorted(
        [p for p in pc_dir.iterdir() if p.is_dir() and p.name.startswith("iteration_")],
        key=lambda p: int(p.name.split("_")[-1]),
    )
    if not iters:
        raise FileNotFoundError(f"No iteration_* directories under {pc_dir}")
    ply = iters[-1] / "point_cloud.ply"
    if not ply.is_file():
        raise FileNotFoundError(f"Missing {ply}")
    return ply


def run_synthetic_smoke(
    fg_obj: FrozenGaussianObject,
    bg_obj: Optional[FrozenBackground],
    cameras: Sequence[CameraView],
    out_dir: Path,
) -> dict:
    """Render synthetic targets at known rigid offsets and verify 6-DoF recovery."""
    D = fg_obj.bbox_diag
    cases = [
        ("trans_0.08D", torch.tensor([0.08 * D, 0.0, 0.0]), torch.tensor([0.0, 0.0, 0.0])),
        ("rot_20deg_z", torch.tensor([0.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, math.radians(20.0)])),
        ("combined_0.1D_25deg", torch.tensor([0.06 * D, -0.05 * D, 0.04 * D]), torch.tensor([math.radians(10.0), math.radians(-12.0), math.radians(18.0)])),
    ]

    summary = {"bbox_diag_D": round(D, 4), "num_fg_points": fg_obj.num_points, "cases": []}
    for case_name, t_gt, omega_gt in cases:
        gt_pose = PoseSE3(pivot=fg_obj.centroid, init_omega=omega_gt, init_t=t_gt, device=fg_obj.device)
        init_pose = PoseSE3(pivot=fg_obj.centroid, device=fg_obj.device)

        cache: Dict[float, tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = {}

        def target_provider(scale: float):
            if scale not in cache:
                rgbs, masks = {}, {}
                with torch.no_grad():
                    for cam in cameras:
                        rgbs[cam.cam_name] = render_pose_rgb(cam, fg_obj, gt_pose, bg_obj=bg_obj, scale=scale)
                        masks[cam.cam_name] = (render_pose_silhouette(cam, fg_obj, gt_pose, bg_obj=bg_obj, scale=scale) > 0.25).float()
                cache[scale] = (rgbs, masks)
            return cache[scale]

        res = refine_pose(fg_obj, cameras, target_provider, init_pose=init_pose, bg_obj=bg_obj)
        e_t, e_R_deg = pose_error(res.pose.R(), res.pose.t, gt_pose.R(), gt_pose.t)

        # Render contact sheet at 1/4 res
        vis_scale = 0.25
        gt_rgbs, gt_masks = target_provider(vis_scale)
        with torch.no_grad():
            init_rgbs = {c.cam_name: render_pose_rgb(c, fg_obj, init_pose, bg_obj=bg_obj, scale=vis_scale) for c in cameras}
            rec_rgbs = {c.cam_name: render_pose_rgb(c, fg_obj, res.pose, bg_obj=bg_obj, scale=vis_scale) for c in cameras}
            rec_masks = {c.cam_name: render_pose_silhouette(c, fg_obj, res.pose, bg_obj=bg_obj, scale=vis_scale) for c in cameras}

        case_dir = out_dir / case_name
        _save_contact_sheet(
            case_dir / "contact_sheet.png",
            cameras, init_rgbs, rec_rgbs, gt_rgbs, gt_masks, rec_masks,
            title=f"Synthetic {case_name}: e_t={e_t:.4f} ({e_t/max(D,1e-6):.3f}D), e_R={e_R_deg:.2f} deg, time={res.elapsed_s:.2f}s",
        )
        _save_loss_plot(case_dir / "loss_curve.png", res.loss_history, res.mask_loss_history, res.rgb_loss_history, res.stage_boundaries, f"Loss: {case_name}")

        rec_entry = {
            "case": case_name,
            "gt": gt_pose.summary_dict(),
            "recovered": res.pose.summary_dict(),
            "e_t": round(e_t, 6),
            "e_t_over_D": round(e_t / max(D, 1e-6), 5),
            "e_R_deg": round(e_R_deg, 3),
            "initial_loss": round(res.loss_history[0], 5),
            "final_loss": round(res.loss_history[-1], 5),
            "iters": res.total_iters,
            "elapsed_s": round(res.elapsed_s, 3),
        }
        summary["cases"].append(rec_entry)
        print(f"[synthetic:{case_name}] e_t={e_t:.4f} ({e_t/D:.3f}D), e_R={e_R_deg:.2f} deg, loss {res.loss_history[0]:.4f}->{res.loss_history[-1]:.4f}, {res.elapsed_s:.2f}s")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "synthetic_smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_real_smoke(
    scene_dir: Path,
    fg_obj: FrozenGaussianObject,
    bg_obj: Optional[FrozenBackground],
    cameras: Sequence[CameraView],
    frame_indices: Sequence[int],
    out_dir: Path,
    bg_scene_dir: Optional[Path] = None,
    mask_thresh: float = 0.08,
    warm_start: bool = True,
) -> dict:
    """Track real multi-view frames from an 8_12 motion scene and save visual diagnostics."""
    # Cache static background reference images per scale (from real BG scene if available, else rendered BG)
    bg_ref_cache: Dict[float, Dict[str, torch.Tensor]] = {}

    def get_bg_refs(scale: float) -> Dict[str, torch.Tensor]:
        if scale not in bg_ref_cache:
            refs: Dict[str, torch.Tensor] = {}
            for cam in cameras:
                hw = cam.scaled_hw(scale)
                if bg_scene_dir is not None and (bg_scene_dir / cam.cam_name).is_dir():
                    refs[cam.cam_name] = load_frame_rgb(bg_scene_dir, cam.cam_name, frame_idx=1, target_hw=hw, device=fg_obj.device)
                elif bg_obj is not None:
                    refs[cam.cam_name] = render_static_bg_rgb(cam, bg_obj, scale=scale)
                else:
                    refs[cam.cam_name] = torch.zeros((3, hw[0], hw[1]), dtype=torch.float32, device=fg_obj.device)
            bg_ref_cache[scale] = refs
        return bg_ref_cache[scale]

    prev_pose = PoseSE3(pivot=fg_obj.centroid, device=fg_obj.device)
    records = []

    for fidx in frame_indices:
        frame_cache: Dict[float, tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = {}

        def target_provider(scale: float, _fidx=fidx):
            if scale not in frame_cache:
                bg_refs = get_bg_refs(scale)
                rgbs, masks = {}, {}
                for cam in cameras:
                    hw = cam.scaled_hw(scale)
                    obs = load_frame_rgb(scene_dir, cam.cam_name, frame_idx=_fidx, target_hw=hw, device=fg_obj.device)
                    rgbs[cam.cam_name] = obs
                    masks[cam.cam_name] = estimate_fg_mask_from_bg_diff(obs, bg_refs[cam.cam_name], threshold=mask_thresh, morph_radius=2)
                frame_cache[scale] = (rgbs, masks)
            return frame_cache[scale]

        init_pose = prev_pose.clone_detached() if warm_start else PoseSE3(pivot=fg_obj.centroid, device=fg_obj.device)
        res = refine_pose(fg_obj, cameras, target_provider, init_pose=init_pose, bg_obj=bg_obj)
        prev_pose = res.pose.clone_detached()

        vis_scale = 0.25
        gt_rgbs, gt_masks = target_provider(vis_scale)
        with torch.no_grad():
            init_rgbs = {c.cam_name: render_pose_rgb(c, fg_obj, init_pose, bg_obj=bg_obj, scale=vis_scale) for c in cameras}
            rec_rgbs = {c.cam_name: render_pose_rgb(c, fg_obj, res.pose, bg_obj=bg_obj, scale=vis_scale) for c in cameras}
            rec_masks = {c.cam_name: render_pose_silhouette(c, fg_obj, res.pose, bg_obj=bg_obj, scale=vis_scale) for c in cameras}

        fdir = out_dir / f"frame_{fidx:05d}"
        s = res.pose.summary_dict()
        _save_contact_sheet(
            fdir / "contact_sheet.png",
            cameras, init_rgbs, rec_rgbs, gt_rgbs, gt_masks, rec_masks,
            title=f"{scene_dir.name} frame {fidx}: |t|={s['t_norm']:.3f}, angle={s['angle_deg']:.1f} deg, loss {res.loss_history[0]:.3f}->{res.loss_history[-1]:.3f}",
        )
        _save_loss_plot(fdir / "loss_curve.png", res.loss_history, res.mask_loss_history, res.rgb_loss_history, res.stage_boundaries, f"Loss: frame {fidx}")

        rec = {
            "frame_idx": int(fidx),
            "pose": s,
            "initial_loss": round(res.loss_history[0], 5),
            "final_loss": round(res.loss_history[-1], 5),
            "iters": res.total_iters,
            "elapsed_s": round(res.elapsed_s, 3),
        }
        records.append(rec)
        print(f"[real:{scene_dir.name} f={fidx:04d}] |t|={s['t_norm']:.4f} t={s['t']} angle={s['angle_deg']:.2f} deg, loss {res.loss_history[0]:.4f}->{res.loss_history[-1]:.4f}, {res.elapsed_s:.2f}s")

    # Trajectory plot across sampled frames
    if len(records) >= 2:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        fs = [r["frame_idx"] for r in records]
        ts = np.array([r["pose"]["t"] for r in records])
        oms = np.array([r["pose"]["omega_deg"] for r in records])
        ax1.plot(fs, ts[:, 0], "o-", label="tx")
        ax1.plot(fs, ts[:, 1], "o-", label="ty")
        ax1.plot(fs, ts[:, 2], "o-", label="tz")
        ax1.set_ylabel("Translation (scene units)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax2.plot(fs, oms[:, 0], "o-", label="rx (deg)")
        ax2.plot(fs, oms[:, 1], "o-", label="ry (deg)")
        ax2.plot(fs, oms[:, 2], "o-", label="rz (deg)")
        ax2.set_xlabel("Frame Index")
        ax2.set_ylabel("Axis-Angle (deg)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig.suptitle(f"Recovered 6-DoF Trajectory: {scene_dir.name}")
        fig.tight_layout()
        fig.savefig(out_dir / "trajectory.png", dpi=120)
        plt.close(fig)

    summary = {"scene": str(scene_dir), "bbox_diag_D": round(fg_obj.bbox_diag, 4), "frames": records}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "real_smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Phase 1 8_12 pose recovery smoke test.")
    parser.add_argument("--mode", choices=["synthetic", "real", "both"], default="both")
    parser.add_argument("--scene", type=Path, required=True, help="Undistorted multipleview scene directory")
    parser.add_argument("--fg-run", type=Path, required=True, help="Compositional run directory with foreground PLY")
    parser.add_argument("--bg-ply", type=Path, default=Path("assets/backgrounds/8_12_background/background.ply"))
    parser.add_argument("--bg-scene", type=Path, default=Path("data/multipleview/8_12_background_undistorted"))
    parser.add_argument("--appearance-json", type=Path, default=None, help="Optional appearance_adapter_state.json (defaults to <fg-run>/train_out/appearance_adapter_state.json)")
    parser.add_argument("--cams", type=str, default="cam01,cam03,cam05,cam07,cam09", help="Comma-separated camera subset (or 'all')")
    parser.add_argument("--frames", type=str, default="1,40,80,120,160,200,240,280", help="Comma-separated 1-based frame indices for real mode")
    parser.add_argument("--mask-thresh", type=float, default=0.08)
    parser.add_argument("--no-warm-start", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cam_list = None if args.cams.strip().lower() == "all" else [c.strip() for c in args.cams.split(",") if c.strip()]
    cameras = load_colmap_cameras(args.scene, cam_names=cam_list, device=device)
    print(f"Loaded {len(cameras)} cameras from {args.scene}: {[c.cam_name for c in cameras]}")

    fg_ply = _find_latest_ply(args.fg_run)
    fg_obj = FrozenGaussianObject.from_ply(fg_ply, device=device, min_opacity=0.01)
    print(f"Loaded FG object from {fg_ply}: N={fg_obj.num_points}, centroid={fg_obj.centroid.tolist()}, D={fg_obj.bbox_diag:.4f}")

    app_json = args.appearance_json or (args.fg_run / "train_out" / "appearance_adapter_state.json")
    bg_obj = None
    if args.bg_ply is not None and args.bg_ply.is_file():
        bg_obj = FrozenBackground(args.bg_ply, appearance_state_json=app_json if app_json.is_file() else None, device=device)
        print(f"Loaded frozen BG from {args.bg_ply}: N={bg_obj.num_points}, adapter={'yes' if app_json.is_file() else 'no'}")

    base_out = args.out or (Path("pose_recovery/outputs") / f"smoke_{args.scene.name}")
    if args.mode in ("synthetic", "both"):
        run_synthetic_smoke(fg_obj, bg_obj, cameras, base_out / "synthetic")
    if args.mode in ("real", "both"):
        fidxs = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
        bg_scene = args.bg_scene if args.bg_scene.is_dir() else None
        run_real_smoke(
            scene_dir=args.scene,
            fg_obj=fg_obj,
            bg_obj=bg_obj,
            cameras=cameras,
            frame_indices=fidxs,
            out_dir=base_out / "real",
            bg_scene_dir=bg_scene,
            mask_thresh=args.mask_thresh,
            warm_start=not args.no_warm_start,
        )


if __name__ == "__main__":
    main()
