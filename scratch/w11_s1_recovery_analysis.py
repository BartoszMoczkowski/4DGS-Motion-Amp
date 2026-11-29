#!/usr/bin/env python3
"""scratch/w11_s1_recovery_analysis.py — W11 S1 perfect-case recovery readout.

Fits the known f0 = 5.690745121784875 Hz phasor on per-Gaussian trajectories
extracted from a trained 4DGS run (seg_extract trajectories.npz) and compares
against the capture's gt_motion_info.json ground truth.

Usage (venv python):
    python scratch/w11_s1_recovery_analysis.py <run_dir> [--capture-dir assets/w11_s1_v4/capture]

Readouts (W11 doc section 3, S1 row): per-point complex amplitude/phase, spatially
averaged housing phasor (amplitude ratio + phase + direction vs GT axis), static
leakage (off-target population mean phasor), per-point f0 SNR.

Scale handling: convert.default normalizes the scene (scene_scale.json total_scale,
internal_units = meters * total_scale). GT physical amplitudes are converted to the
same internal frame before comparison.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

F0_FALLBACK = 5.690745121784875


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--capture-dir", default="assets/w11_s1_v4/capture")
    args = ap.parse_args()
    run = Path(args.run_dir)
    cap = Path(args.capture_dir)

    d = np.load(run / "trajectories.npz")
    traj = d["traj"].astype(np.float64)
    times = d["times"].astype(np.float64)
    canon = d["canonical_xyz"].astype(np.float64)
    opa = d["opacity"].astype(np.float64)

    scene = run.parent / (run.name.replace("s1b", "2da9330d"))  # scale lives in the convert run
    scale_files = list(run.glob("convert_out/**/scene_scale.json")) + \
        list((run.parent / "w11_s1_v4-2da9330d").glob("convert_out/**/scene_scale.json"))
    scale = json.load(open(scale_files[0]))["total_scale"]
    gt = json.load(open(cap / "gt_motion_info.json", encoding="utf-8"))
    f0 = float(gt.get("frequency_hz", F0_FALLBACK))
    amp_m = float(gt["amplitude_3d_m"])
    axis = np.array(gt["axis"], dtype=np.float64)
    n_frames = int(gt["frame_count"])
    fps = float(gt["fps"])
    t_fit = times * ((n_frames - 1) / fps) if times.max() <= 1.0 else times

    hb = np.array(gt["housing_bbox"]) * scale
    cen = np.array(gt["housing_center"]) * scale
    half = (hb[1] - hb[0]) / 2

    A = np.stack([np.ones_like(t_fit),
                  np.cos(2 * np.pi * f0 * t_fit),
                  np.sin(2 * np.pi * f0 * t_fit)], axis=1)
    pinv = np.linalg.pinv(A)

    def analyze(mask, name):
        X = traj[mask]
        coef = np.einsum("mtn,tk->mnk", X, pinv.T)   # (M, spatial=3, coeff=3)
        cos_c, sin_c = coef[:, :, 1], coef[:, :, 2]
        recon = np.einsum("tk,mnk->mtn", A, coef)
        noise = (X - recon).std(axis=1).mean(axis=1)
        amp = np.hypot(cos_c, sin_c)
        amp_3d = np.linalg.norm(amp, axis=1) / scale * 1000          # mm
        snr = np.linalg.norm(amp, axis=1) / (noise * np.sqrt(2) + 1e-12)
        mean_cos = cos_c.mean(0) / scale * 1000
        mean_sin = sin_c.mean(0) / scale * 1000
        print(f"{name}: N={int(mask.sum())}")
        print(f"  per-point 3D f0 amplitude (mm): median {np.median(amp_3d):.4f} "
              f"p25 {np.percentile(amp_3d, 25):.4f} p75 {np.percentile(amp_3d, 75):.4f}")
        print(f"  f0 SNR: median {np.median(snr):.1f}, >3: {(snr > 3).mean() * 100:.1f}%")
        print(f"  population-mean cos (mm): {mean_cos.round(4)}")
        print(f"  population-mean sin (mm): {mean_sin.round(4)}")
        return amp_3d, mean_cos, mean_sin

    core = np.all(np.abs(canon - cen) <= half * 1.05, axis=1) & (opa > 0.5)
    shell = np.all(np.abs(canon - cen) <= half * 1.3, axis=1) & (opa > 0.1)
    amp_h, mc, ms = analyze(core, "housing core")
    analyze(shell & ~core, "housing shell")
    _, sc, ss = analyze(~shell, "static")

    gt_vec = axis * amp_m * 1000
    gt_dir = gt_vec / np.linalg.norm(gt_vec)
    rec = ms
    rec_amp = np.linalg.norm(rec)
    cos_sim = float(np.dot(rec, gt_vec) / (rec_amp * np.linalg.norm(gt_vec) + 1e-12))
    proj = float(np.dot(rec, gt_dir))
    quadrature = float(np.linalg.norm(rec - proj * gt_dir))
    phase_gt = math.degrees(math.atan2(np.linalg.norm(gt_vec), 0.0))       # pure sine
    phase_rec = math.degrees(math.atan2(proj, float(np.dot(mc, gt_dir))))
    static_proj = float(np.dot(ss, gt_dir))

    print(f"\nGT 3D amplitude: {amp_m * 1000:.4f} mm along {axis.round(3)}")
    print(f"housing core recovery: amplitude ratio {np.median(amp_h) / (amp_m * 1000):.3f} (median), "
          f"population phasor {rec_amp:.4f} mm ({rec_amp / (amp_m * 1000) * 100:.1f}% of GT)")
    print(f"direction cos-sim vs GT axis: {cos_sim:.3f}")
    print(f"in-axis {proj:.4f} mm, quadrature {quadrature:.4f} mm, "
          f"phase {phase_rec:.1f} deg (GT {phase_gt:.1f})")
    print(f"static leakage (in-axis): {static_proj:.4f} mm "
          f"({abs(static_proj) / (abs(proj) + 1e-12) * 100:.0f}% of housing)")


if __name__ == "__main__":
    main()
