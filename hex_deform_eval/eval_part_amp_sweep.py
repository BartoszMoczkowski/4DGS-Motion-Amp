"""Evaluate post-segmentation part-joining (K = 1, 2, 3, 5, raw) for per-part motion amplification on L1_u.

Runs inside ``pipeline-cuda`` and outputs under ``hex_deform_eval/runs/part_amp_sweep/``:
- ``part_amp_sweep_cam01.mp4``: 2x3 side-by-side comparison video (Unamplified, K=1, K=2, K=3, K=5, K=19 raw)
- ``part_amp_sweep_temporal_activity.jpg``: 2x3 temporal std (15x) heatmap comparing amplification localization
- ``part_amp_sweep_summary.json``: merge maps, part sizes, and amplification diagnostics per K
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_CORE_DIR = str(Path(__file__).resolve().parents[1] / "core")
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

import cv2
import numpy as np
import torch

from motion_amp.part_merge import build_per_gaussian_gain, merge_segmentation_parts
from .background_allocation import image_array
from .known_motion_oracle import load_groups
from .roi_background import labelled_panel


def _load_l1u(run_dir: Path, scene_path: Path, iteration: int):
    import mmengine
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


def _bandpass_pos3d(
    means_seq: torch.Tensor,
    freq_low_rel: float,
    freq_high_rel: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(temporal_mean [N, 3, 1], delta_filtered [N, 3, T])``."""
    # means_seq: [N, 3, T]
    n_frames = means_seq.shape[-1]
    t_mean = means_seq.mean(dim=-1, keepdim=True)
    delta = means_seq - t_mean
    fft_d = torch.fft.rfft(delta, dim=-1, norm="ortho")
    freqs = torch.fft.rfftfreq(n_frames, device=means_seq.device)
    f_max = freqs.max()
    mask = (freqs >= freq_low_rel * f_max) & (freqs <= freq_high_rel * f_max)
    delta_f = torch.fft.irfft(fft_d * mask, dim=-1, norm="ortho", n=n_frames)
    return t_mean, delta_f


def run_sweep(
    run_dir: Path,
    seg_npz: Path,
    scene_path: Path,
    out_dir: Path,
    *,
    iteration: int = 30000,
    camera_name: str = "cam01",
    amp_factor: float = 8.0,
    part_coherence: float = 1.0,
    freq_low_rel: float = 0.50,
    freq_high_rel: float = 0.65,
    part_counts: tuple[int | None, ...] = (1, 2, 3, 5, None),
    fps: int = 25,
) -> None:
    from diff_gaussian_rasterization import GaussianRasterizer
    from motion_amp.renderer import render_mod

    out_dir.mkdir(parents=True, exist_ok=True)
    scene, gaussians, pipeline, background = _load_l1u(run_dir, scene_path, iteration)
    cameras = scene.getTrainCameras()
    meta = cameras.dataset

    cam_indices = [
        (int(meta.image_frame_indices[i]), i)
        for i in range(len(cameras))
        if meta.image_cam_names[i] == camera_name
    ]
    cam_indices.sort(key=lambda pair: pair[0])
    n_frames = len(cam_indices)
    print(f"[part_sweep] Extracting {n_frames} frames for {camera_name} from {run_dir.name} @{iteration}...")

    # Extract per-frame Gaussian parameters once (CPU-offloaded for non-pos3d to keep VRAM low)
    means3d_list = []
    other_frames = []
    raster_settings = []
    with torch.no_grad():
        for _, ds_idx in cam_indices:
            cam = cameras[ds_idx]
            m3d, m2d, sc, rot, op, shs, col, cov, rset = render_mod(
                cam, gaussians, pipeline, background, stage="fine", cam_type=scene.dataset_type
            )
            means3d_list.append(m3d.detach().cpu())
            other_frames.append(
                (
                    m2d.detach().cpu(),
                    sc.detach().cpu(),
                    rot.detach().cpu(),
                    op.detach().cpu(),
                    shs.detach().cpu() if shs is not None else None,
                    col.detach().cpu() if col is not None else None,
                    cov.detach().cpu() if cov is not None else None,
                )
            )
            raster_settings.append(rset)

    means_seq = torch.stack(means3d_list, dim=-1).cuda()  # [N, 3, T]
    pos3d_traj_np = means_seq.permute(0, 2, 1).detach().cpu().numpy()  # [N, T, 3]
    raw_labels = np.load(seg_npz)["labels"]
    t_mean, delta_f = _bandpass_pos3d(means_seq, freq_low_rel, freq_high_rel)

    tile_w, tile_h = 640, 360

    def _render_sequence(amped_means: torch.Tensor) -> list[np.ndarray]:
        frames_bgr = []
        with torch.no_grad():
            for fi in range(n_frames):
                m2d, sc, rot, op, shs, col, cov = other_frames[fi]
                rasterizer = GaussianRasterizer(raster_settings=raster_settings[fi])
                rendered, _, _ = rasterizer(
                    means3D=amped_means[:, :, fi].contiguous(),
                    means2D=m2d.cuda(),
                    shs=shs.cuda(),
                    colors_precomp=col.cuda() if col is not None else None,
                    opacities=op.cuda(),
                    scales=sc.cuda(),
                    rotations=rot.cuda(),
                    cov3D_precomp=cov.cuda() if cov is not None else None,
                )
                bgr = image_array(rendered.clamp(0.0, 1.0))
                frames_bgr.append(cv2.resize(bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA))
        return frames_bgr

    print("[part_sweep] Rendering unamplified baseline...")
    seq_by_label: dict[str, list[np.ndarray]] = {"Unamplified L1_u": _render_sequence(means_seq)}
    summary: dict[str, dict] = {}

    for k in part_counts:
        merged, info = merge_segmentation_parts(raw_labels, pos3d_traj_np, target_n_parts=k)
        k_eff = info["final_n_parts"]
        tag = f"K={k_eff} ({'raw' if k is None else 'joined'}) {int(amp_factor)}x"
        print(f"[part_sweep] Rendering {tag} | sizes={info['part_sizes']}")

        delta_mod = delta_f.clone()
        lbl_t = torch.as_tensor(merged, device=delta_mod.device, dtype=torch.long)
        if part_coherence > 0.0:
            for pid in range(k_eff):
                mask = lbl_t == pid
                if int(mask.sum().item()) > 1:
                    pmean = delta_mod[mask].mean(dim=0, keepdim=True)
                    delta_mod[mask] = (1.0 - part_coherence) * delta_mod[mask] + part_coherence * pmean

        gains = build_per_gaussian_gain(merged, base_factor=amp_factor)
        gains_t = torch.as_tensor(gains, device=delta_mod.device, dtype=delta_mod.dtype).view(-1, 1, 1)
        amped_means = t_mean + gains_t * delta_mod

        # Measure within-foreground displacement std (coherence) and RMS amplitude
        fg_mask = lbl_t >= 0
        fg_disp = (amped_means[fg_mask] - t_mean[fg_mask])
        fg_rms = float(fg_disp.pow(2).sum(dim=1).mean().sqrt().item())
        bg_mask = lbl_t < 0
        bg_diff = float((amped_means[bg_mask] - means_seq[bg_mask]).abs().max().item()) if int(bg_mask.sum()) > 0 else 0.0

        seq_by_label[tag] = _render_sequence(amped_means)
        summary[tag] = {
            "target_n_parts": k,
            "final_n_parts": k_eff,
            "part_coherence": part_coherence,
            "amp_factor": amp_factor,
            "fg_rms_disp_amplified": fg_rms,
            "bg_max_abs_delta_vs_raw": bg_diff,
            "part_sizes": info["part_sizes"],
            "merge_map": info["merge_map"],
        }

    # Write 2x3 comparison MP4
    panel_keys = list(seq_by_label.keys())
    video_path = out_dir / f"part_amp_sweep_{camera_name}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None
    for fi in range(n_frames):
        panels = [labelled_panel(seq_by_label[k][fi], f"{k} (f={fi + 1:03d})", (tile_w, tile_h)) for k in panel_keys]
        grid = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:6])])
        if writer is None:
            fh, fw = grid.shape[:2]
            writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (fw, fh))
        writer.write(grid)
    if writer is not None:
        writer.release()
    print(f"[part_sweep] Wrote {video_path}")

    # Write 2x3 temporal std (15x) heatmap
    def _std_heat(frames: list[np.ndarray]) -> np.ndarray:
        arr = np.stack([f.astype(np.float32) for f in frames], axis=0)
        s = arr.std(axis=0).mean(axis=2)
        return cv2.applyColorMap(np.clip(s * 15.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    t_panels = [labelled_panel(_std_heat(seq_by_label[k]), f"{k} temporal std 15x", (tile_w, tile_h)) for k in panel_keys]
    t_grid = np.vstack([np.hstack(t_panels[:3]), np.hstack(t_panels[3:6])])
    heat_path = out_dir / f"part_amp_sweep_{camera_name}_temporal_activity.jpg"
    cv2.imwrite(str(heat_path), t_grid, [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"[part_sweep] Wrote {heat_path}")

    summary_path = out_dir / "part_amp_sweep_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[part_sweep] Wrote {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("/workspace/runs/turbine_r1_missing_6_undistorted_l1u-98675757"))
    parser.add_argument("--seg-npz", type=Path, default=Path("/workspace/runs/turbine_r1_missing_6_undistorted_l1u-98675757/phase_c/seg_lm_S3c_multicut_calibrated.npz"))
    parser.add_argument("--scene", type=Path, default=Path("/workspace/data/multipleview/turbine_r1_missing_6_undistorted"))
    parser.add_argument("--out", type=Path, default=Path("/workspace/hex_deform_eval/runs/part_amp_sweep"))
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--camera", type=str, default="cam01")
    parser.add_argument("--amp-factor", type=float, default=8.0)
    parser.add_argument("--part-coherence", type=float, default=1.0)
    args = parser.parse_args()
    run_sweep(
        args.run_dir,
        args.seg_npz,
        args.scene,
        args.out,
        iteration=args.iteration,
        camera_name=args.camera,
        amp_factor=args.amp_factor,
        part_coherence=args.part_coherence,
    )


if __name__ == "__main__":
    main()
