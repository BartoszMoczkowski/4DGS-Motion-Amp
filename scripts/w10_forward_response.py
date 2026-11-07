#!/usr/bin/env python3
"""W10 (S0) imposed-motion forward-response report generator.

Runs the deterministic fixtures in core/scene/imposed_motion.py through the
shared deformation dispatch and measures fundamental complex gain, phase error,
waveform residual, off-target distortion, and branch attribution against the
preregistered gates (amplitude ratio 0.95-1.05, |phase| < 2 deg, off-target
fraction < 0.01). Writes JSON + markdown to runs/w10_s0_forward_response/.

Host-runnable (CPU torch): uv run python scripts/w10_forward_response.py
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = REPO_ROOT / "core"
for directory in (REPO_ROOT, CORE_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

# scene/__init__ pulls gaussian_model -> simple_knn (linux-only CUDA ext); stub it on host.
if "simple_knn" not in sys.modules and sys.platform != "linux":
    import types

    knn = types.ModuleType("simple_knn")
    knn_c = types.ModuleType("simple_knn._C")
    knn_c.distCUDA2 = lambda *args, **kwargs: None
    knn._C = knn_c
    sys.modules["simple_knn"] = knn
    sys.modules["simple_knn._C"] = knn_c

from scene import imposed_motion as im


OUT_DIR = REPO_ROOT / "runs" / "w10_s0_forward_response"
GATES = {"amplitude_ratio": [0.95, 1.05], "phase_error_deg": 2.0, "off_target_fraction": 0.01}


def git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def evaluate_fixture(name: str, scene, signal, branch: str, times: np.ndarray) -> dict:
    traj = im.sample_branch_trajectory(scene, times, branch=branch)
    fit = im.fit_phasor_3d(traj, times, signal.frequency_hz)
    idx = signal.indices
    axis = np.asarray(signal.axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    cos_p = fit["cos_coeff"][idx] @ axis
    sin_p = fit["sin_coeff"][idx] @ axis
    ref_cos = signal.amplitude_m * np.sin(np.radians(signal.phase_deg))
    ref_sin = signal.amplitude_m * np.cos(np.radians(signal.phase_deg))
    cross = cos_p * ref_sin - sin_p * ref_cos
    dot = cos_p * ref_cos + sin_p * ref_sin
    amp_ratio = fit["amplitude_3d_m"][idx] / max(signal.amplitude_m, 1e-12)
    # full-waveform residual against the analytic imposed signal
    imposed = signal.displacement_m(times)
    recovered = traj[:, idx, :] - scene.get_xyz.numpy()[None, idx, :]
    wave_err = np.linalg.norm(recovered - imposed[:, None, :], axis=2)
    return {
        "fixture": name,
        "branch": branch,
        "n_points": int(len(idx)),
        "amplitude_ratio_min": float(amp_ratio.min()),
        "amplitude_ratio_max": float(amp_ratio.max()),
        "phase_error_deg_max": float(np.abs(np.degrees(np.arctan2(cross, dot))).max()),
        "off_target_fraction_max": float(fit["off_target_fraction"][idx].max()),
        "waveform_residual_max_m": float(wave_err.max()),
        "waveform_residual_rms_m": float(wave_err.mean()),
        "gates": {
            "amplitude": bool(amp_ratio.min() >= GATES["amplitude_ratio"][0] and amp_ratio.max() <= GATES["amplitude_ratio"][1]),
            "phase": bool(np.abs(np.degrees(np.arctan2(cross, dot))).max() < GATES["phase_error_deg"]),
            "off_target": bool(fit["off_target_fraction"][idx].max() < GATES["off_target_fraction"]),
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    times = im.off_grid_times(im.camera_like_times(n_cameras=10))
    results = []

    scene, sig = im.make_component_translation_fixture(amplitude_m=2e-3, phase_deg=30.0)
    results.append(evaluate_fixture("component_translation", scene, sig, "component_only", times))

    scene, sig = im.make_residual_translation_fixture(amplitude_m=1.5e-3, phase_deg=-45.0)
    results.append(evaluate_fixture("residual_translation", scene, sig, "hexplane_only", times))

    for relation in ("sum", "cancel", "quadrature"):
        scene, (res_sig, comp_sig) = im.make_combined_fixture(
            residual_amplitude_m=1.5e-3, component_amplitude_m=1.0e-3, relation=relation
        )
        # total expected signal for attribution checks
        class Total:
            frequency_hz = res_sig.frequency_hz
            indices = res_sig.indices
            axis = res_sig.axis
            amplitude_m = {
                "sum": 2.5e-3,
                "cancel": 0.0,
                "quadrature": float(np.hypot(1.5e-3, 1.0e-3)),
            }[relation]
            # total = A_res sin(wt) + A_comp sin(wt+90) = A_res sin + A_comp cos
            # => cos-coeff = A sin(phase) = A_comp, sin-coeff = A cos(phase) = A_res
            phase_deg = {
                "sum": 0.0,
                "cancel": 0.0,
                "quadrature": float(np.degrees(np.arctan2(1.0e-3, 1.5e-3))),
            }[relation]

            @staticmethod
            def displacement_m(times_s):
                t = np.asarray(times_s, dtype=np.float64).reshape(-1)
                axis = np.asarray(res_sig.axis, dtype=np.float64)
                axis = axis / np.linalg.norm(axis)
                w = 2.0 * np.pi * res_sig.frequency_hz
                phase = np.radians(Total.phase_deg)
                mag = Total.amplitude_m * np.sin(w * t + phase)
                return mag[:, None] * axis[None, :]

        total = Total
        if relation == "cancel":
            # zero signal: verify near-silence instead of phasor gates
            traj = im.sample_branch_trajectory(scene, times, branch="combined")
            recovered = traj - scene.get_xyz.numpy()[None, :, :]
            silence = float(np.linalg.norm(recovered, axis=2).max())
            results.append({
                "fixture": f"combined_{relation}", "branch": "combined",
                "n_points": traj.shape[1],
                "residual_norm_max_m": silence,
                # float32 dispatch residue observed at 2.4e-07 m
                "gates": {"cancellation_silence": silence < 1e-6},
            })
        else:
            results.append(evaluate_fixture(f"combined_{relation}", scene, total, "combined", times))

    # rotation fixture: report recovered angle amplitude vs imposed
    scene, sig = im.make_rigid_rotation_fixture(amplitude_rad=0.02, phase_deg=15.0)
    traj = im.sample_branch_trajectory(scene, times, branch="component_only")
    xyz = scene.get_xyz.numpy()
    disp = traj - xyz[None, :, :]
    # displacement magnitude = theta * |axis-perpendicular center offset|
    omega = np.asarray(sig.axis, dtype=np.float64)
    omega = omega / np.linalg.norm(omega)
    centered = xyz - np.asarray([0.1, -0.2, 0.3])
    perp = centered - (centered @ omega)[:, None] * omega[None, :]
    lever = np.linalg.norm(perp, axis=1)
    theta_est = np.linalg.norm(disp, axis=2) / np.maximum(lever[None, :], 1e-9)
    # per-point amplitude via the RMS identity (mean|sin| would give 2/pi * A)
    theta_amp = np.sqrt(2.0 * (theta_est**2).mean(axis=0))
    results.append({
        "fixture": "rigid_rotation", "branch": "component_only",
        "imposed_angle_amplitude_rad": 0.02,
        "recovered_angle_amplitude_rad_mean": float(theta_amp.mean()),
        "angle_ratio_mean": float(theta_amp.mean() / 0.02),
        "gates": {"rotation_amplitude": bool(abs(theta_amp.mean() / 0.02 - 1.0) < 0.05)},
    })

    # static control
    scene, _ = im.make_static_control_fixture()
    traj = im.sample_branch_trajectory(scene, times, branch="combined")
    spread = float(np.linalg.norm(traj - traj[0:1], axis=2).max())
    results.append({
        "fixture": "static_control", "branch": "combined",
        "max_spread_m": spread,
        "gates": {"static_silence": spread < 1e-9},
    })

    payload = {
        "schema_version": "w10.s0_forward_response.v1",
        "git_revision": git_revision(),
        "gates": GATES,
        "time_base": "physical_seconds; nonuniform camera timestamps + off-grid samples",
        "f0_hz": im.F0_HZ,
        "results": results,
    }
    out_json = OUT_DIR / "forward_response.json"
    out_json.write_text(json.dumps(payload, indent=2))

    lines = [
        "# W10 (S0) imposed-motion forward response",
        "",
        f"Evaluator: `w10.s0_forward_response.v1`; git `{payload['git_revision']}`; f0 = {im.F0_HZ} Hz.",
        f"Gates: amplitude ratio {GATES['amplitude_ratio']}, |phase| < {GATES['phase_error_deg']} deg, off-target < {GATES['off_target_fraction']}.",
        "",
        "| Fixture | Branch | Amp ratio min/max | Phase err (deg) | Off-target max | Waveform RMS (m) | Gates |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        gates = ", ".join(f"{k}:{'PASS' if v else 'FAIL'}" for k, v in r["gates"].items())

        def _f(key, nd=6):
            value = r.get(key)
            return "—" if value is None else f"{value:.{nd}f}"

        lines.append(
            f"| {r['fixture']} | {r['branch']} | "
            f"{_f('amplitude_ratio_min')}/{_f('amplitude_ratio_max')} | "
            f"{_f('phase_error_deg_max', 4)} | {_f('off_target_fraction_max', 2)} | "
            f"{_f('waveform_residual_rms_m', 2)} | {gates} |"
        )
    lines += [
        "",
        "Exact-identities (gain invariance, branch isolation, default no-op) are covered by "
        "`orchestrator/tests/test_w10_imposed_motion.py`.",
    ]
    (OUT_DIR / "report.md").write_text("\n".join(lines))
    print(f"wrote {out_json} and {OUT_DIR / 'report.md'}")
    for r in results:
        print(f"  {r['fixture']:24s} gates: {r['gates']}")


if __name__ == "__main__":
    main()
