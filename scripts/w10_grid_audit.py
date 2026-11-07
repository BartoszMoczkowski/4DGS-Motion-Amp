#!/usr/bin/env python3
"""W10 §5.1 analytic temporal-grid audit (diagnostic model).

Scalar linear-interpolation response of the imposed f0 sinusoid at 200/400/800
bins (plus the E3-rerun's actual 300-bin grid), evaluated at grid nodes,
off-grid times, and the exact nonuniform camera timestamps. Quantifies the
best-case attenuation/phase/waveform distortion a linear time grid can impose
on the 5.690745 Hz fundamental. Per W10: a diagnostic model, NOT a bound on
the full HexPlane-plus-decoder network; the paired training ablation (§5.2)
tests the real network.

Host-runnable: uv run python scripts/w10_grid_audit.py
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "core"))

# scene/__init__ pulls gaussian_model -> simple_knn (linux-only CUDA ext); stub it on host.
if "simple_knn" not in sys.modules and sys.platform != "linux":
    import types

    knn = types.ModuleType("simple_knn")
    knn_c = types.ModuleType("simple_knn._C")
    knn_c.distCUDA2 = lambda *args, **kwargs: None
    knn._C = knn_c
    sys.modules["simple_knn"] = knn
    sys.modules["simple_knn._C"] = knn_c

from scene.imposed_motion import (  # noqa: E402
    DURATION_S,
    F0_HZ,
    FPS,
    N_FRAMES,
    camera_like_times,
    off_grid_times,
)


OUT_DIR = REPO_ROOT / "runs" / "w10_s0_forward_response"


def git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def linear_interpolated_sinusoid(times_s: np.ndarray, n_bins: int, f0: float = F0_HZ) -> np.ndarray:
    """Sample sin(2 pi f0 t) through a normalized [0,1] grid with n_bins cells.

    Grid nodes at i/(n_bins) for i in 0..n_bins-1 spanning the full duration
    convention t in [0, DURATION_S] (N/fps). Piecewise-linear between nodes.
    """
    t = np.asarray(times_s, dtype=np.float64).reshape(-1)
    nodes = (np.arange(n_bins) / n_bins) * DURATION_S
    values = np.sin(2.0 * np.pi * f0 * nodes)
    idx = np.clip(np.searchsorted(nodes, t, side="right") - 1, 0, n_bins - 2)
    t0 = nodes[idx]
    t1 = nodes[idx + 1]
    v0 = values[idx]
    v1 = values[idx + 1]
    w = (t - t0) / np.maximum(t1 - t0, 1e-12)
    return v0 + w * (v1 - v0)


def measure(times_s: np.ndarray, n_bins: int) -> dict:
    sig = np.sin(2.0 * np.pi * F0_HZ * times_s)
    rec = linear_interpolated_sinusoid(times_s, n_bins)
    # phasor fit of the recovered signal at f0 (W8 convention z = c_cos - i c_sin;
    # a pure sine has phasor phase -90 deg, so phase ERROR is measured against that)
    design = np.column_stack(
        (np.ones_like(times_s), np.cos(2 * np.pi * F0_HZ * times_s), np.sin(2 * np.pi * F0_HZ * times_s))
    )
    coeff, *_ = np.linalg.lstsq(design, rec, rcond=None)
    amp = float(np.hypot(coeff[1], coeff[2]))
    phasor_phase = float(np.degrees(np.arctan2(-coeff[2], coeff[1])))
    phase = (phasor_phase - (-90.0) + 180.0) % 360.0 - 180.0
    recon = design @ coeff
    resid = rec - recon
    total = float(((rec - rec.mean()) ** 2).mean())
    return {
        "n_bins": n_bins,
        "amplitude_gain": amp,  # true sinusoid has amplitude 1.0
        "phase_error_deg": phase,
        "off_target_fraction": float((resid**2).mean() / total) if total > 0 else 0.0,
        "waveform_rms_error": float(np.sqrt(((rec - sig) ** 2).mean())),
        "grid_hz": n_bins / DURATION_S,
        "cycles_per_cell": F0_HZ * DURATION_S / n_bins,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cam_times = camera_like_times(n_cameras=10)
    eval_sets = {
        "grid_nodes_300bin": (np.arange(300) / 300) * DURATION_S,
        "camera_timestamps_nonuniform": cam_times,
        "off_grid": off_grid_times(cam_times),
    }
    bins_list = [200, 300, 400, 800]
    table = {}
    for set_name, times in eval_sets.items():
        table[set_name] = [measure(times, b) for b in bins_list]

    payload = {
        "schema_version": "w10.grid_audit.v1",
        "git_revision": git_revision(),
        "f0_hz": F0_HZ,
        "duration_s": DURATION_S,
        "span_s": (N_FRAMES - 1) / FPS,
        "convention": "duration N/fps; grid spans normalized [0,1]",
        "note": "Scalar linear-interpolation diagnostic model, NOT a bound on the HexPlane+decoder network.",
        "results": table,
    }
    out = OUT_DIR / "grid_audit.json"
    out.write_text(json.dumps(payload, indent=2))

    lines = [
        "# W10 §5.1 analytic temporal-grid audit",
        "",
        "Scalar linear interpolation of the f0 sinusoid through a normalized [0,1] time grid.",
        f"Duration convention: {DURATION_S:.6f} s (N/fps); first-to-last span {(N_FRAMES - 1) / FPS:.6f} s. "
        "f0 = 5.690745 Hz.",
        "",
        "| Eval set | Bins | Grid rate (Hz) | Cycles/cell | Amp gain | Phase err (deg) | Off-target frac | Waveform RMS err |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for set_name, rows in table.items():
        for r in rows:
            lines.append(
                f"| {set_name} | {r['n_bins']} | {r['grid_hz']:.3f} | {r['cycles_per_cell']:.3f} | "
                f"{r['amplitude_gain']:.4f} | {r['phase_error_deg']:+.3f} | {r['off_target_fraction']:.4f} | "
                f"{r['waveform_rms_error']:.4f} |"
            )
    lines += [
        "",
        "The E3-rerun uses a 300-bin time grid (kplanes resolution [64, 64, 64, 300]).",
        "This audit does NOT test the learned HexPlane basis; see the paired ablation (§5.2).",
    ]
    (OUT_DIR / "grid_audit.md").write_text("\n".join(lines))
    print(f"wrote {out} and {OUT_DIR / 'grid_audit.md'}")
    for set_name, rows in table.items():
        for r in rows:
            print(f"  {set_name:32s} bins={r['n_bins']:4d} amp_gain={r['amplitude_gain']:.4f} phase={r['phase_error_deg']:+.3f}deg offtarget={r['off_target_fraction']:.4f}")


if __name__ == "__main__":
    main()
