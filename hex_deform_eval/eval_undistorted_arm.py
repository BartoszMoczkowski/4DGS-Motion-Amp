"""Unified raw-image + ROI + held-out camera + 5.69 Hz motion evaluator for undistorted turbine arms.

Runs inside the CUDA container (for rendering) and writes ``eval_arm_summary.json``
plus preview sheets under ``<run_dir>/eval_<iter>k/``.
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

from .background_allocation import distribution, image_array, ssim_map
from .known_motion_oracle import load_groups, make_scene
from .roi_background import labelled_panel


def _training_wall_time(run_dir: Path, iteration: int) -> float | None:
    for path in (run_dir / "logs" / "train.log", run_dir / "train.log"):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        matches = re.findall(rf"/{iteration} \[(\d+):(\d+)<", text)
        if matches:
            minutes, seconds = matches[-1]
            return float(int(minutes) * 60 + int(seconds))
    return None


def _load_roi_mask(roi_dir: Path, cam_name: str, h: int, w: int) -> np.ndarray | None:
    npy_path = roi_dir / "roi_masks" / f"{cam_name}.npy"
    if npy_path.is_file():
        m = np.load(npy_path)
        if m.ndim == 3:
            m = m[..., 0]
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        return m > 0.5
    for candidate in (
        roi_dir / "roi_masks" / f"{cam_name}.png",
        roi_dir / f"{cam_name}.png",
    ):
        if candidate.is_file():
            m = cv2.imread(str(candidate), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            return m > 127
    return None


def _masked_metrics(
    rendered_t,
    target_t,
    ssim_t,
    mask_bool: np.ndarray,
) -> tuple[float, float, float]:
    import torch

    mask_t = torch.from_numpy(mask_bool).to(rendered_t.device)
    diff = rendered_t - target_t  # [3, H, W]
    sel = diff[:, mask_t]
    l1_val = float(sel.abs().mean().detach().cpu())
    mse_val = float(sel.square().mean().detach().cpu())
    psnr_val = float(-10.0 * np.log10(mse_val + 1e-12))
    ssim_val = float(ssim_t[0, :, mask_t].mean().detach().cpu())
    return l1_val, psnr_val, ssim_val


def _motion_diagnostics(
    traj_path: Path,
    cam_centers: np.ndarray,
    drive_bin: int = 74,
    fps: float = 20.004,
) -> dict:
    data = np.load(traj_path)
    if "traj" in data:
        # [N, T, 3] -> [T, N, 3]
        means = np.transpose(data["traj"], (1, 0, 2))
        opacities = data["opacity"].reshape(-1)
    else:
        means = data["means"]  # [T, N, 3]
        opacities = data["opacities"].reshape(-1)
    active = opacities >= 0.1
    m = means[:, active, :]  # [T, N_act, 3]
    T = m.shape[0]

    center = cam_centers.mean(axis=0)
    mean_pos = m.mean(axis=0)
    dists = np.linalg.norm(mean_pos - center[None, :], axis=1)

    disp = m - mean_pos[None, :, :]
    max_disp = np.linalg.norm(disp, axis=2).max(axis=0)

    # FFT along time axis
    fft_vals = np.fft.rfft(disp, axis=0)  # [F, N_act, 3]
    power = (np.abs(fft_vals) ** 2).sum(axis=2)  # [F, N_act]
    power[0, :] = 0.0
    freqs = np.fft.rfftfreq(T, d=1.0 / fps)

    total_pow = power.sum(axis=0).clip(min=1e-18)
    lt1_mask = (freqs > 0.0) & (freqs < 1.0)
    ge4_mask = freqs >= 4.0
    band_lo = max(1, drive_bin - 2)
    band_hi = min(power.shape[0] - 1, drive_bin + 2)
    band_mask = np.zeros_like(freqs, dtype=bool)
    band_mask[band_lo : band_hi + 1] = True

    # RMS displacement in 5.69 Hz band (Parseval: 2 * sum(P_k) / T^2)
    rms569 = np.sqrt(2.0 * power[band_mask, :].sum(axis=0) / (T * T))

    def _zone_stats(zmask: np.ndarray) -> dict:
        n = int(zmask.sum())
        if n == 0:
            return {"n_active": 0, "pct_active": 0.0}
        return {
            "n_active": n,
            "pct_active": float(100.0 * n / m.shape[1]),
            "max_disp_p50": float(np.percentile(max_disp[zmask], 50)),
            "max_disp_p90": float(np.percentile(max_disp[zmask], 90)),
            "max_disp_p99": float(np.percentile(max_disp[zmask], 99)),
            "rms569_p50": float(np.percentile(rms569[zmask], 50)),
            "rms569_p90": float(np.percentile(rms569[zmask], 90)),
            "share_lt1hz": float((power[lt1_mask][:, zmask].sum(axis=0) / total_pow[zmask]).mean()),
            "share_ge4hz": float((power[ge4_mask][:, zmask].sum(axis=0) / total_pow[zmask]).mean()),
            "share_5p69hz": float((power[band_mask][:, zmask].sum(axis=0) / total_pow[zmask]).mean()),
        }

    inner = dists < 2.2
    mid = (dists >= 2.2) & (dists < 4.5)
    outer = dists >= 4.5

    inner_s = _zone_stats(inner)
    mid_s = _zone_stats(mid)
    outer_s = _zone_stats(outer)

    drift_ratio = (
        float(outer_s["max_disp_p90"] / max(inner_s["max_disp_p90"], 1e-12))
        if outer_s["n_active"] > 0 and inner_s["n_active"] > 0
        else 0.0
    )

    # Top-10% inner mover phase coherence R at drive_bin
    phase_r = 0.0
    if inner.sum() >= 10:
        inner_idx = np.where(inner)[0]
        thresh = np.percentile(rms569[inner_idx], 90)
        top_idx = inner_idx[rms569[inner_idx] >= thresh]
        if len(top_idx) > 0:
            cvec = fft_vals[drive_bin, top_idx, :]  # [K, 3] complex
            # Project onto dominant real direction of top movers
            dom_axis = np.argmax(np.abs(cvec).sum(axis=0))
            phases = np.angle(cvec[:, dom_axis])
            phase_r = float(np.abs(np.mean(np.exp(1j * phases))))

    return {
        "n_total": int(len(opacities)),
        "n_active": int(m.shape[1]),
        "inner_2p2": inner_s,
        "mid_2p2_4p5": mid_s,
        "outer_4p5": outer_s,
        "drift_ratio_outer_p90_over_inner_p90": drift_ratio,
        "inner_top10_phase_coherence_R": phase_r,
    }


def evaluate_arm(
    run_dir: Path,
    scene_path: Path,
    roi_dir: Path,
    iteration: int,
    holdout_cameras: list[str],
    frame_indices: tuple[int, ...] = (0, 130, 260),
) -> dict:
    config_bridge = run_dir / "train_default_arguments_bridge.py"
    model_dir = run_dir / "train_out"
    out = run_dir / f"eval_{iteration // 1000}k"
    (out / "previews").mkdir(parents=True, exist_ok=True)

    # Build a temporary eval config with holdout_cameras=[] so ALL 10 cameras are loaded for eval
    eval_cfg = out / "eval_bridge.py"
    bridge_text = config_bridge.read_text(encoding="utf-8")
    bridge_text = re.sub(r"'holdout_cameras'\s*:\s*\[[^\]]*\]", "'holdout_cameras': []", bridge_text)
    eval_cfg.write_text(bridge_text, encoding="utf-8")

    import mmengine
    import torch
    from gaussian_renderer import render
    from scene import GaussianModel, Scene

    dataset, _, pipeline, hidden = load_groups(eval_cfg)
    cfg_obj = mmengine.Config.fromfile(str(eval_cfg))
    mp_cfg = cfg_obj.get("ModelParams", {})
    for k, v in mp_cfg.items():
        setattr(dataset, k, v)
    dataset.holdout_cameras = []
    dataset.source_path = str(scene_path)
    dataset.model_path = str(model_dir)
    gaussians = GaussianModel(dataset.sh_degree, hidden)
    scene = Scene(dataset, gaussians, load_iteration=iteration)
    if mp_cfg.get("deform_roi_only") and mp_cfg.get("deform_roi_bbox"):
        gaussians._deform_roi_bbox = tuple(float(v) for v in mp_cfg["deform_roi_bbox"])

    opacity = gaussians.get_opacity.detach().cpu().numpy().reshape(-1)
    max_scale = gaussians.get_scaling.detach().cpu().numpy().max(axis=1)
    pop_stats = {
        "gaussian_count": int(len(opacity)),
        "opacity": distribution(opacity),
        "max_scale": distribution(max_scale),
    }

    white_bg = bool(getattr(dataset, "white_background", False))
    bg_val = 1.0 if white_bg else 0.0
    background = torch.tensor([bg_val, bg_val, bg_val], device="cuda")

    cameras = scene.getTrainCameras()
    metadata = cameras.dataset
    eval_frames = set(frame_indices)
    holdout_set = set(holdout_cameras)
    preview_cams = {"cam01", "cam04", "cam05", "cam09"}

    cam_centers = []
    seen_cams = set()
    records = []

    with torch.no_grad():
        for index in range(len(cameras)):
            frame_idx = int(metadata.image_frame_indices[index])
            if frame_idx not in eval_frames:
                continue
            camera = cameras[index]
            if camera.cam_name not in seen_cams:
                seen_cams.add(camera.cam_name)
                cam_centers.append(camera.camera_center.detach().cpu().numpy())

            pkg = render(camera, gaussians, pipeline, background, stage="fine")
            rendered = pkg["render"].clamp(0.0, 1.0)
            target = camera.original_image.cuda()[:3]
            diff = rendered - target
            smap = ssim_map(rendered[None], target[None])

            full_l1 = float(diff.abs().mean().detach().cpu())
            full_mse = float(diff.square().mean().detach().cpu())
            full_psnr = float(-10.0 * np.log10(full_mse + 1e-12))
            full_ssim = float(smap.mean().detach().cpu())

            rec = {
                "camera": camera.cam_name,
                "is_holdout": camera.cam_name in holdout_set,
                "frame_zero_based": frame_idx,
                "full_l1": full_l1,
                "full_psnr": full_psnr,
                "full_ssim": full_ssim,
            }

            roi_mask = _load_roi_mask(roi_dir, camera.cam_name, rendered.shape[1], rendered.shape[2])
            if roi_mask is not None and roi_mask.any() and (~roi_mask).any():
                rl1, rpsnr, rssim = _masked_metrics(rendered, target, smap, roi_mask)
                bl1, bpsnr, bssim = _masked_metrics(rendered, target, smap, ~roi_mask)
                rec.update(
                    {
                        "roi_l1": rl1,
                        "roi_psnr": rpsnr,
                        "roi_ssim": rssim,
                        "background_l1": bl1,
                        "background_psnr": bpsnr,
                        "background_ssim": bssim,
                    }
                )
            records.append(rec)

            if frame_idx == 0 and camera.cam_name in preview_cams:
                raw_np = image_array(target)
                ren_np = image_array(rendered)
                err = np.max(np.abs(raw_np.astype(np.int16) - ren_np.astype(np.int16)), axis=2)
                heat = cv2.applyColorMap(np.clip(err * 8, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                tag = "HOLDOUT" if camera.cam_name in holdout_set else "TRAIN"
                panels = [
                    labelled_panel(raw_np, f"{camera.cam_name} [{tag}] raw f1", (1280, 720)),
                    labelled_panel(ren_np, f"@{iteration // 1000}k PSNR={full_psnr:.2f}dB ROI={rec.get('roi_psnr', 0):.2f}dB", (1280, 720)),
                    labelled_panel(heat, "Abs error (8x)", (1280, 720)),
                ]
                cv2.imwrite(str(out / "previews" / f"{camera.cam_name}_frame_00001.jpg"), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 92])

    def _agg(subset: list[dict]) -> dict:
        if not subset:
            return {}
        keys = ("full_l1", "full_psnr", "full_ssim", "roi_l1", "roi_psnr", "roi_ssim", "background_l1", "background_psnr", "background_ssim")
        return {k: float(np.mean([r[k] for r in subset if k in r])) for k in keys if any(k in r for r in subset)}

    per_camera = {cam: _agg([r for r in records if r["camera"] == cam]) for cam in sorted({r["camera"] for r in records})}

    motion = {}
    traj_path = run_dir / "trajectories.npz"
    if traj_path.is_file() and cam_centers:
        motion = _motion_diagnostics(traj_path, np.asarray(cam_centers))

    summary = {
        "run_id": run_dir.name,
        "iteration": iteration,
        "holdout_cameras": holdout_cameras,
        "frames_evaluated": len(records),
        "training_wall_time_s": _training_wall_time(run_dir, iteration),
        "population": pop_stats,
        "raw_mean": _agg(records),
        "train_cameras_mean": _agg([r for r in records if not r["is_holdout"]]),
        "holdout_cameras_mean": _agg([r for r in records if r["is_holdout"]]),
        "per_camera": per_camera,
        "motion": motion,
    }
    (out / "eval_arm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--scene", type=Path, default=Path("/workspace/data/multipleview/turbine_r1_missing_6_undistorted"))
    parser.add_argument("--roi-dir", type=Path, default=Path("/workspace/hex_deform_eval/data/turbine_r1_missing_6_undistorted_roi_v3"))
    parser.add_argument("--iteration", type=int, default=15000)
    parser.add_argument("--holdout", nargs="*", default=[])
    args = parser.parse_args()
    summary = evaluate_arm(args.run_dir, args.scene, args.roi_dir, args.iteration, args.holdout)
    print(json.dumps({
        "run_id": summary["run_id"],
        "iteration": summary["iteration"],
        "wall_time_s": summary["training_wall_time_s"],
        "gaussians": summary["population"]["gaussian_count"],
        "raw_mean": summary["raw_mean"],
        "holdout_cameras_mean": summary["holdout_cameras_mean"],
        "motion": summary["motion"],
    }, indent=2))


if __name__ == "__main__":
    main()
