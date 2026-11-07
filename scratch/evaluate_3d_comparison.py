import numpy as np
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.eval_multiview_wobble import evaluate_3d_trajectories

runs = {
    "E1a": "runs/turbine_r1_missing_6_w1_e1a-5c67daa2",
    "E1b": "runs/turbine_r1_missing_6_w1_e1b-5a361a54",
    "E2":  "runs/turbine_r1_missing_6_w3_e2-fda6282c",
    "E3":  "runs/turbine_r1_missing_6_w4_e3-10e6ad8b",
}

fps = 20.004025315610498
f0 = 5.690745

results = {}

for name, rdir in runs.items():
    npz_path = Path(rdir) / "trajectories.npz"
    if not npz_path.exists():
        print(f"Skipping {name}: {npz_path} does not exist")
        continue
    
    data = np.load(npz_path)
    # data has 'trajectories' or 'traj_3d' or 'xyz'
    keys = list(data.keys())
    print(f"{name} keys: {keys}")
    if "trajectories" in data:
        traj = data["trajectories"] # shape (N, T, 3) or (T, N, 3)
    elif "traj_3d" in data:
        traj = data["traj_3d"]
    elif "arr_0" in data:
        traj = data["arr_0"]
    else:
        traj = data[keys[0]]
    
    if traj.shape[1] == 261 and traj.shape[2] == 3:
        pass
    elif traj.shape[0] == 261 and traj.shape[2] == 3:
        traj = np.transpose(traj, (1, 0, 2))
    print(f"{name} traj shape: {traj.shape}")

    # Canonical coords (t=0 or mean)
    canon = traj[:, 0, :]

    # 3D Trajectory diagnostics
    diag = evaluate_3d_trajectories(traj, fps=fps, f0=f0, canonical_xyz=canon)
    
    # FFT spectrum analysis
    # Center trajectories
    traj_centered = traj - np.mean(traj, axis=1, keepdims=True)
    # FFT over time axis
    T = traj.shape[1]
    freqs = np.fft.rfftfreq(T, d=1.0/fps)
    fft_vals = np.fft.rfft(traj_centered, axis=1) # (N, T//2 + 1, 3)
    power_per_dim = np.abs(fft_vals) ** 2
    power = np.sum(power_per_dim, axis=-1) # (N, T//2 + 1)
    mean_power = np.mean(power, axis=0) # across Gaussians

    # Top dominant frequency across all Gaussians
    # Skip DC bin 0
    top_freq_idx = np.argmax(mean_power[1:]) + 1
    top_freq = freqs[top_freq_idx]

    # Specific bins:
    drift_idx = np.argmin(np.abs(freqs - 0.077))
    f0_idx = np.argmin(np.abs(freqs - f0))

    results[name] = {
        "n_gaussians": diag.n_gaussians,
        "gini": diag.gini_coefficient,
        "spread_ratio": diag.top_decile_spread_ratio,
        "phase_coherence": diag.phase_coherence_r,
        "p50_amp": diag.p50_amp,
        "p90_amp": diag.p90_amp,
        "p99_amp": diag.p99_amp,
        "max_amp": diag.max_amp,
        "drift_ratio": diag.drift_ratio,
        "drift_detected": diag.global_drift_detected,
        "top_freq": float(top_freq),
        "f0_power": float(mean_power[f0_idx]),
        "drift_power": float(mean_power[drift_idx]),
        "f0_drift_ratio": float(mean_power[f0_idx] / (mean_power[drift_idx] + 1e-8)),
        "summary": diag.summary,
    }
    print(f"=== {name} ===")
    print(diag.summary)
    print(f"Top Freq: {top_freq:.4f} Hz, f0 power: {mean_power[f0_idx]:.4f}, drift power: {mean_power[drift_idx]:.4f}, ratio: {mean_power[f0_idx] / (mean_power[drift_idx] + 1e-8):.4f}")

with open("scratch/trajectory_3d_comparison.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved comparison to scratch/trajectory_3d_comparison.json")
