"""Read-only diagnostics for interleaved multi-camera temporal sampling."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data/multipleview/lab_6_12_wind_7ms_250rpm_w96/offsets.json"
data = json.loads(PATH.read_text(encoding="utf-8"))
fps = float(data["fps"])
n_frames = int(data["frame_count"])
offsets = {k: float(v) for k, v in data["offsets_s"].items()}
drifts = {k: float(v) for k, v in data["drift_s_per_s"].items()}
period = 1.0 / fps
shaft_hz = 250.0 / 60.0

print(f"fps={fps:.9f}, frame_period_ms={period * 1000:.6f}")
print(f"cameras={len(offsets)}, frames/camera={n_frames}")
print(f"aggregate_mean_rate_hz={fps * len(offsets):.6f}")
print(f"mean_samples_per_shaft_rev={fps * len(offsets) / shaft_hz:.6f}")
print(f"mean_samples_per_apparent_180_cycle={fps * len(offsets) / (2 * shaft_hz):.6f}")

print("\nOffsets and shaft phase shifts:")
for cam, offset in sorted(offsets.items(), key=lambda kv: kv[1] % period):
    frame_phase = (offset % period) / period
    print(
        f"  {cam}: offset_ms={offset * 1000:9.5f}, "
        f"frame_phase={frame_phase:.6f}, "
        f"shaft_shift_deg={(offset * shaft_hz * 360.0):8.3f}"
    )

frame_phases = np.array(sorted((v % period) / period for v in offsets.values()))
wrapped = np.roll(frame_phases, -1)
wrapped[-1] += 1.0
frame_gaps = wrapped - frame_phases
print("\nWithin-frame offset coverage:")
print(f"  largest_gap_fraction={frame_gaps.max():.6f}")
print(f"  largest_gap_ms={frame_gaps.max() * period * 1000:.6f}")
print(f"  largest_gap_shaft_deg={frame_gaps.max() * period * shaft_hz * 360.0:.6f}")
print(f"  largest_gap_apparent_2x_deg={frame_gaps.max() * period * 2 * shaft_hz * 360.0:.6f}")

all_times = np.array(
    sorted(
        (1.0 + drifts[cam]) * (i / fps) + offset
        for cam, offset in offsets.items()
        for i in range(n_frames)
    )
)
lo = max(offsets.values())
hi = min((1.0 + drifts[cam]) * ((n_frames - 1) / fps) + offset for cam in offsets)
central = all_times[(all_times >= lo) & (all_times <= hi)]
dt = np.diff(central)
print("\nInterleaved physical timestamps (overlap interval only):")
print(f"  samples={len(central)}")
print(f"  median_dt_ms={np.median(dt) * 1000:.6f}")
print(f"  mean_dt_ms={np.mean(dt) * 1000:.6f}")
print(f"  p95_dt_ms={np.percentile(dt, 95) * 1000:.6f}")
print(f"  max_dt_ms={np.max(dt) * 1000:.6f}")
print(f"  max_gap_shaft_deg={np.max(dt) * shaft_hz * 360.0:.6f}")
print(f"  max_gap_apparent_2x_deg={np.max(dt) * 2 * shaft_hz * 360.0:.6f}")

for horizon in (24, 96):
    times = np.array(
        [
            (1.0 + drifts[cam]) * (i / fps) + offset
            for cam, offset in offsets.items()
            for i in range(horizon)
        ]
    )
    phases = np.sort((times * shaft_hz) % 1.0)
    gaps = np.diff(np.r_[phases, phases[0] + 1.0])
    print(f"\nRotor-phase coverage over {horizon} frame indices:")
    print(f"  observations={len(phases)}")
    print(f"  mean_gap_deg={np.mean(gaps) * 360.0:.6f}")
    print(f"  p95_gap_deg={np.percentile(gaps, 95) * 360.0:.6f}")
    print(f"  max_gap_deg={np.max(gaps) * 360.0:.6f}")
