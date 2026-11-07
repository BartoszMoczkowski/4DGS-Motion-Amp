import numpy as np
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.eval_multiview_wobble import evaluate_3d_trajectories

fps = 20.004025315610498
f0 = 5.690745

runs = {
    "E1a": "runs/turbine_r1_missing_6_w1_e1a-5c67daa2",
    "E1b": "runs/turbine_r1_missing_6_w1_e1b-5a361a54",
    "E2":  "runs/turbine_r1_missing_6_w3_e2-fda6282c",
    "E3":  "runs/turbine_r1_missing_6_w4_e3-10e6ad8b",
}

print("="*80)
print("AUDIT: Standarized 3D Trajectory Evaluation Across All Ladder Runs")
print("="*80)

summary_official = {}
summary_physical = {}

for name, rdir in runs.items():
    npz_path = Path(rdir) / "trajectories.npz"
    data = np.load(npz_path)
    traj = data["traj"]
    canon = data.get("canonical_xyz", traj[:, 0, :])
    times_norm = data.get("times", None)
    
    # 1. Official eval_multiview_wobble convention (times=times_norm in [0, 1))
    diag_official = evaluate_3d_trajectories(
        traj_3d=traj,
        f0=f0,
        fps=fps,
        times=times_norm,
        canonical_xyz=canon,
    )
    summary_official[name] = {
        "n_gaussians": diag_official.n_gaussians,
        "p50_mm": diag_official.p50_amp * 1000,
        "p90_mm": diag_official.p90_amp * 1000,
        "p99_mm": diag_official.p99_amp * 1000,
        "max_mm": diag_official.max_amp * 1000,
        "gini": diag_official.gini_coefficient,
        "spread_ratio": diag_official.top_decile_spread_ratio,
        "phase_coherence": diag_official.phase_coherence_r,
        "drift_ratio": diag_official.drift_ratio,
    }
    
    # 2. Physical timebase convention (times=None -> t in [0, 13.05s])
    diag_physical = evaluate_3d_trajectories(
        traj_3d=traj,
        f0=f0,
        fps=fps,
        times=None,
        canonical_xyz=canon,
    )
    summary_physical[name] = {
        "n_gaussians": diag_physical.n_gaussians,
        "p50_mm": diag_physical.p50_amp * 1000,
        "p90_mm": diag_physical.p90_amp * 1000,
        "p99_mm": diag_physical.p99_amp * 1000,
        "max_mm": diag_physical.max_amp * 1000,
        "gini": diag_physical.gini_coefficient,
        "spread_ratio": diag_physical.top_decile_spread_ratio,
        "phase_coherence": diag_physical.phase_coherence_r,
        "drift_ratio": diag_physical.drift_ratio,
    }

print("\n--- CONVENTION A: Official eval_multiview_wobble (Normalized Time [0, 1)) ---")
print(f"{'Run':<6} | {'Pts':<7} | {'p50 (mm)':<9} | {'p90 (mm)':<9} | {'p99 (mm)':<9} | {'Max (mm)':<9} | {'Gini':<6} | {'Spread':<7} | {'Coherence':<9} | {'Drift Ratio'}")
for name, m in summary_official.items():
    print(f"{name:<6} | {m['n_gaussians']:<7} | {m['p50_mm']:<9.2f} | {m['p90_mm']:<9.2f} | {m['p99_mm']:<9.2f} | {m['max_mm']:<9.2f} | {m['gini']:<6.3f} | {m['spread_ratio']:<7.3f} | {m['phase_coherence']:<9.3f} | {m['drift_ratio']:.3f}")

print("\n--- CONVENTION B: Physical Timebase (t in [0, 13.05 s], 5.69 Hz physical) ---")
print(f"{'Run':<6} | {'Pts':<7} | {'p50 (mm)':<9} | {'p90 (mm)':<9} | {'p99 (mm)':<9} | {'Max (mm)':<9} | {'Gini':<6} | {'Spread':<7} | {'Coherence':<9} | {'Drift Ratio'}")
for name, m in summary_physical.items():
    print(f"{name:<6} | {m['n_gaussians']:<7} | {m['p50_mm']:<9.2f} | {m['p90_mm']:<9.2f} | {m['p99_mm']:<9.2f} | {m['max_mm']:<9.2f} | {m['gini']:<6.3f} | {m['spread_ratio']:<7.3f} | {m['phase_coherence']:<9.3f} | {m['drift_ratio']:.3f}")

with open("scratch/reconciled_audit_metrics.json", "w") as f:
    json.dump({"official_normalized": summary_official, "physical_time": summary_physical}, f, indent=2)
print("\nWrote reconciled metrics to scratch/reconciled_audit_metrics.json")
