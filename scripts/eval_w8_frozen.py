#!/usr/bin/env python3
"""W8/T56 frozen, artifact-only evaluation and run reconciliation.

This tool never trains, renders, or modifies a baseline run.  It inventories the
preserved artifacts, reconstructs legacy W2 optical phasors, and evaluates the
stored *combined* Gaussian trajectories with an explicit physical time base.
Missing branch-only exports and stable Gaussian identities remain INCONCLUSIVE.

Usage:
    uv run python scripts/eval_w8_frozen.py
    uv run python scripts/eval_w8_frozen.py --output-dir runs/w8_frozen_evaluation
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

import numpy as np


EVALUATOR_VERSION = "w8-frozen-1.1.0"
SCHEMA_VERSION = "w8.frozen.v1"
DEFAULT_FPS = 20.004025315610498
DEFAULT_F0_HZ = 5.690745121784875
BRANCHES = frozenset({"canonical", "hexplane_only", "component_only", "combined"})
REPO_ROOT = Path(__file__).resolve().parent.parent

RUN_CONDITIONS: dict[str, dict[str, str]] = {
    "E1b": {
        "run_id": "turbine_r1_missing_6_w1_e1b-5a361a54",
        "interpretation": "Timing-only baseline; earlier consistent comparison approximately 20.45 dB.",
    },
    "E2": {
        "run_id": "turbine_r1_missing_6_w3_e2-fda6282c",
        "interpretation": "Soft-weighting diagnostic; physical recovery was not established.",
    },
    "E2-residual-L2": {
        "run_id": "turbine_r1_missing_6_w3_e2_residual_l2-10e6ad8b",
        "interpretation": "Regularizer-only control; component stayed near initialization.",
    },
    "E3-active-unstable": {
        "run_id": "turbine_r1_missing_6_w4_e3_active_unstable-625cdb58",
        "interpretation": "Engaged but gauge-unstable component run; not a stable W4 baseline.",
    },
    "E3-rerun": {
        "run_id": "turbine_r1_missing_6_w4_e3-9b471697",
        "interpretation": "Best visual motion so far, not a physically validated baseline.",
    },
}

HISTORICAL_PROTOCOL: dict[str, Any] = {
    "protocol_id": "historical-reconciliation-v1",
    "real_min_r2": 0.50,
    "render_min_r2": 0.50,
    "real_min_amplitude_px": 0.05,
    "amplitude_ratio_bounds": [0.70, 1.30],
    "max_absolute_phase_error_deg": 45.0,
    "max_complex_vector_error": 0.60,
    "note": (
        "Retains the historical R2 and approximately +/-30% amplitude gates. "
        "This is not the stricter research-proposed 0.80-1.25 / 10 degree protocol."
    ),
}

METRIC_DEFINITIONS: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "evaluator_version": EVALUATOR_VERSION,
    "time": {
        "authoritative_unit": "s",
        "normalized_capture_duration_conversion": "t_sec = t_normalized * (capture_N / capture_fps)",
        "capture_duration": "N/fps",
        "first_to_last_sample_span": "(N-1)/fps",
        "ambiguous_auto_detection": "rejected",
    },
    "motion_branch_labels": sorted(BRANCHES),
    "population_labels": [
        "full",
        "diagnostic_opacity_ge_0_1",
        "matched_identity (requires stable IDs and an explicit match table)",
    ],
    "metric_families": {
        "canonical_displacement": {
            "reference_position": "canonical_xyz",
            "rms": "sqrt(mean_t(sum_xyz((x_t-canonical_xyz)^2)))",
            "maximum": "max_t(||x_t-canonical_xyz||_2)",
            "units": "m",
        },
        "mean_anchored_displacement": {
            "reference_position": "temporal_mean_xyz",
            "rms": "sqrt(mean_t(sum_xyz((x_t-mean_t(x))^2)))",
            "units": "m",
        },
        "maximum_excursion": {
            "reference_position": "temporal_mean_xyz",
            "statistic": "max_t(||x_t-mean_t(x)||_2)",
            "units": "m",
            "note": "Total excursion, not harmonic amplitude.",
        },
        "target_band_harmonic_amplitude": {
            "reference_position": "temporal_mean_xyz (constant intercept fitted)",
            "statistic": "sqrt(sum_xyz(cos_coefficient^2+sin_coefficient^2)) at target f0",
            "units": "m",
            "note": "Single-frequency least-squares amplitude, not total excursion.",
        },
    },
    "spectrum": {
        "total_temporal_power": "mean over Gaussians and time of squared mean-anchored 3D displacement; m^2",
        "target_band_power": "0.5 * squared target-band 3D harmonic amplitude; m^2",
        "off_target_residual_power": "max(total_temporal_power-target_band_power, 0); includes residual fit error; m^2",
    },
    "optical": HISTORICAL_PROTOCOL,
    "optical_phasor": "u(t)=c0+c1*cos(w*t)+c2*sin(w*t); Z=c1-i*c2=A*exp(i*phi)",
    "optical_metrics": {
        "amplitude_ratio": "A_render/A_real",
        "signed_phase_residual": "wrap_to_pi(phi_render-phi_real)",
        "absolute_phase_error": "abs(signed_phase_residual) in degrees",
        "signed_time_error": "signed_phase_residual/(2*pi*f0)",
        "complex_vector_error": "abs(Z_render-Z_real)/abs(Z_real)",
    },
}


@dataclass(frozen=True)
class Population:
    """Mandatory population identity attached to every trajectory metric record."""

    label: str
    count: int
    filter_definition: str
    stable_id_sha256: str | None = None
    parent_provenance: str | None = None
    matched_identity: bool = False

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("Population label is mandatory")
        if self.count < 0:
            raise ValueError("Population count cannot be negative")
        if self.matched_identity and not self.stable_id_sha256:
            raise ValueError("Matched populations require a stable-ID digest")


def ensure_comparable(
    left_branch: str,
    left_population: Population,
    right_branch: str,
    right_population: Population,
) -> None:
    """Reject branch or population substitution in a quantitative comparison."""

    if left_branch not in BRANCHES or right_branch not in BRANCHES:
        raise ValueError("Both motion branches must have explicit W8 labels")
    if left_branch != right_branch:
        raise ValueError(f"Incompatible motion branches: {left_branch} != {right_branch}")
    if not left_population.matched_identity or not right_population.matched_identity:
        raise ValueError("Cross-run comparisons require explicit matched identities")
    if (
        left_population.count != right_population.count
        or left_population.stable_id_sha256 != right_population.stable_id_sha256
    ):
        raise ValueError("Matched populations have different stable identities")


def duration_conventions(n_samples: int, fps: float) -> dict[str, float | int]:
    if n_samples < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("n_samples must be positive and fps must be finite and positive")
    return {
        "n_samples": int(n_samples),
        "fps": float(fps),
        "duration_s_n_over_fps": float(n_samples / fps),
        "first_to_last_span_s_n_minus_1_over_fps": float((n_samples - 1) / fps),
    }


def resolve_physical_times(
    times: Sequence[float] | np.ndarray,
    *,
    time_base: str,
    fps: float,
    duration_s: float | None = None,
) -> np.ndarray:
    """Convert only explicitly declared time bases; never infer from numeric range."""

    t = np.asarray(times, dtype=np.float64).reshape(-1)
    if t.size == 0 or not np.all(np.isfinite(t)):
        raise ValueError("Timestamps must be non-empty and finite")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if time_base == "physical_seconds":
        return t.copy()
    if time_base != "normalized_capture_duration":
        raise ValueError(f"Ambiguous or unsupported time base: {time_base!r}")
    if duration_s is None or not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Normalized time requires the physical capture duration")
    if float(np.min(t)) < -1e-6 or float(np.max(t)) > 1.0 + 1e-6:
        raise ValueError("Normalized capture timestamps must lie in [0, 1]")
    return t * float(duration_s)


def fit_harmonic_phasor(signal: Sequence[float], times_s: Sequence[float], f0_hz: float) -> dict[str, Any]:
    """Fit a known phasor at arbitrary, including nonuniform, physical timestamps."""

    u = np.asarray(signal, dtype=np.float64).reshape(-1)
    t = np.asarray(times_s, dtype=np.float64).reshape(-1)
    if u.size != t.size or u.size < 3:
        raise ValueError("Signal and timestamps must have equal lengths >= 3")
    if not np.all(np.isfinite(u)) or not np.all(np.isfinite(t)) or not math.isfinite(f0_hz) or f0_hz <= 0:
        raise ValueError("Phasor inputs must be finite and f0 must be positive")
    omega = 2.0 * np.pi * f0_hz
    design = np.column_stack((np.ones_like(t), np.cos(omega * t), np.sin(omega * t)))
    coeff, _, rank, _ = np.linalg.lstsq(design, u, rcond=None)
    if rank < 3:
        raise ValueError("Harmonic design matrix is rank deficient")
    prediction = design @ coeff
    ss_tot = float(np.sum((u - np.mean(u)) ** 2))
    ss_res = float(np.sum((u - prediction) ** 2))
    r2 = 0.0 if ss_tot < 1e-14 else float(1.0 - ss_res / ss_tot)
    c0, c1, c2 = (float(v) for v in coeff)
    z = complex(c1, -c2)
    return {
        "c0": c0,
        "c1": c1,
        "c2": c2,
        "z_real": float(z.real),
        "z_imag": float(z.imag),
        "amplitude": float(abs(z)),
        "phase_rad": float(np.angle(z)),
        "phase_deg": float(math.degrees(np.angle(z))),
        "r2": r2,
        "f0_hz": float(f0_hz),
        "n_samples": int(u.size),
    }


def _legacy_fit_to_phasor(fit: Mapping[str, Any] | None, prefix: str, f0_hz: float) -> dict[str, Any] | None:
    if fit is None:
        return None
    amp = fit.get(f"{prefix}_amp_px")
    phase = fit.get(f"{prefix}_phase_deg")
    r2 = fit.get(f"{prefix}_r2")
    if amp is None or phase is None:
        return None
    z = float(amp) * np.exp(1j * math.radians(float(phase)))
    return {
        "z_real": float(z.real),
        "z_imag": float(z.imag),
        "amplitude_px": float(amp),
        "phase_deg": float(phase),
        "c1_cos_coefficient": float(z.real),
        "c2_sin_coefficient": float(-z.imag),
        "r2": None if r2 is None else float(r2),
        "f0_hz": float(f0_hz),
        "source": "reconstructed_from_legacy_w2_amplitude_and_phase",
    }


def compare_optical_fits(
    real: Mapping[str, Any] | None,
    render: Mapping[str, Any] | None,
    *,
    protocol: Mapping[str, Any] = HISTORICAL_PROTOCOL,
) -> dict[str, Any]:
    """Apply frozen quality gates while retaining diagnostic phasor discrepancies."""

    reasons: list[str] = []
    result: dict[str, Any] = {
        "amplitude_ratio": None,
        "signed_phase_residual_deg": None,
        "absolute_phase_error_deg": None,
        "signed_time_error_ms": None,
        "complex_vector_error": None,
        "status": "INCONCLUSIVE",
        "reasons": reasons,
        "protocol_id": protocol["protocol_id"],
    }
    if real is None:
        reasons.append("missing_real_track")
        return result
    if render is None:
        reasons.append("missing_render_track")
        return result

    real_values = [real.get("amplitude_px"), real.get("phase_deg"), real.get("r2")]
    render_values = [render.get("amplitude_px"), render.get("phase_deg"), render.get("r2")]
    if any(v is None or not math.isfinite(float(v)) for v in real_values):
        reasons.append("nonfinite_or_incomplete_real_track")
        return result
    if any(v is None or not math.isfinite(float(v)) for v in render_values):
        reasons.append("nonfinite_or_incomplete_render_track")
        return result

    a_real = float(real["amplitude_px"])
    a_render = float(render["amplitude_px"])
    real_r2 = float(real["r2"])
    render_r2 = float(render["r2"])
    z_real = complex(float(real["z_real"]), float(real["z_imag"]))
    z_render = complex(float(render["z_real"]), float(render["z_imag"]))
    f0_hz = float(real["f0_hz"])

    if a_real > 0:
        result["amplitude_ratio"] = float(a_render / a_real)
        result["complex_vector_error"] = float(abs(z_render - z_real) / abs(z_real))
    signed_phase = math.atan2(
        math.sin(math.radians(float(render["phase_deg"]) - float(real["phase_deg"]))),
        math.cos(math.radians(float(render["phase_deg"]) - float(real["phase_deg"]))),
    )
    result["signed_phase_residual_deg"] = float(math.degrees(signed_phase))
    result["absolute_phase_error_deg"] = float(abs(math.degrees(signed_phase)))
    result["signed_time_error_ms"] = float(1000.0 * signed_phase / (2.0 * np.pi * f0_hz))

    quality_reasons: list[str] = []
    if real_r2 < float(protocol["real_min_r2"]):
        quality_reasons.append(f"real_track_r2_below_{float(protocol['real_min_r2']):.2f}")
    if render_r2 < float(protocol["render_min_r2"]):
        quality_reasons.append(f"render_track_r2_below_{float(protocol['render_min_r2']):.2f}")
    if a_real < float(protocol["real_min_amplitude_px"]):
        quality_reasons.append("real_track_amplitude_below_detection_threshold")
    if quality_reasons:
        reasons.extend(quality_reasons)
        return result
    if result["amplitude_ratio"] is None or result["complex_vector_error"] is None:
        reasons.append("zero_real_amplitude_precludes_normalized_comparison")
        return result

    ratio = float(result["amplitude_ratio"])
    low, high = (float(v) for v in protocol["amplitude_ratio_bounds"])
    if ratio < low or ratio > high:
        reasons.append(f"amplitude_ratio_outside_[{low:.2f},{high:.2f}]")
    if float(result["absolute_phase_error_deg"]) > float(protocol["max_absolute_phase_error_deg"]):
        reasons.append("absolute_phase_error_above_45_deg")
    if float(result["complex_vector_error"]) > float(protocol["max_complex_vector_error"]):
        reasons.append("complex_vector_error_above_0_60")
    result["status"] = "FAIL" if reasons else "PASS"
    return result


def _summary(values: np.ndarray) -> dict[str, float | int]:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size == 0:
        return {"count": 0, "p50": None, "p90": None, "p99": None, "max": None, "mean": None}
    return {
        "count": int(v.size),
        "p50": float(np.percentile(v, 50)),
        "p90": float(np.percentile(v, 90)),
        "p99": float(np.percentile(v, 99)),
        "max": float(np.max(v)),
        "mean": float(np.mean(v)),
    }


def _stable_id_digest(ids: np.ndarray | None) -> str | None:
    if ids is None:
        return None
    return hashlib.sha256(np.ascontiguousarray(ids).tobytes()).hexdigest()


def evaluate_trajectory_population(
    trajectories: np.ndarray,
    canonical_xyz: np.ndarray,
    times_s: np.ndarray,
    *,
    f0_hz: float,
    branch: str,
    population: Population,
    chunk_size: int = 2048,
) -> dict[str, Any]:
    """Evaluate separate frozen metric families for one declared branch/population."""

    if branch not in BRANCHES:
        raise ValueError(f"Unknown motion branch: {branch!r}")
    traj = np.asarray(trajectories)
    canonical = np.asarray(canonical_xyz)
    t = np.asarray(times_s, dtype=np.float64).reshape(-1)
    if traj.ndim != 3 or traj.shape[2] != 3:
        raise ValueError(f"Expected trajectories (N,T,3), got {traj.shape}")
    if canonical.shape != (traj.shape[0], 3):
        raise ValueError("canonical_xyz must have shape (N,3)")
    if t.size != traj.shape[1] or t.size < 3:
        raise ValueError("Physical timestamps must match T and contain at least 3 samples")
    if population.count != traj.shape[0]:
        raise ValueError("Population count does not match trajectory rows")
    if not np.all(np.isfinite(traj)) or not np.all(np.isfinite(canonical)) or not np.all(np.isfinite(t)):
        raise ValueError("Trajectory arrays and timestamps must be finite")

    n = traj.shape[0]
    canonical_rms = np.empty(n, dtype=np.float64)
    canonical_max = np.empty(n, dtype=np.float64)
    mean_rms = np.empty(n, dtype=np.float64)
    maximum_excursion = np.empty(n, dtype=np.float64)
    harmonic_amp = np.empty(n, dtype=np.float64)
    total_power = np.empty(n, dtype=np.float64)
    target_power = np.empty(n, dtype=np.float64)
    design = np.column_stack((np.ones_like(t), np.cos(2 * np.pi * f0_hz * t), np.sin(2 * np.pi * f0_hz * t)))
    pinv = np.linalg.pinv(design)

    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        raw = np.asarray(traj[start:stop], dtype=np.float64)
        mean = np.mean(raw, axis=1, keepdims=True)
        centered = raw - mean
        canonical_delta = raw - np.asarray(canonical[start:stop], dtype=np.float64)[:, None, :]
        canonical_norm = np.linalg.norm(canonical_delta, axis=2)
        centered_norm = np.linalg.norm(centered, axis=2)
        canonical_rms[start:stop] = np.sqrt(np.mean(canonical_norm**2, axis=1))
        canonical_max[start:stop] = np.max(canonical_norm, axis=1)
        mean_rms[start:stop] = np.sqrt(np.mean(centered_norm**2, axis=1))
        maximum_excursion[start:stop] = np.max(centered_norm, axis=1)
        total_power[start:stop] = np.mean(centered_norm**2, axis=1)
        coeff = np.stack([raw[:, :, axis] @ pinv.T for axis in range(3)], axis=2)
        harmonic_amp[start:stop] = np.sqrt(np.sum(coeff[:, 1, :] ** 2 + coeff[:, 2, :] ** 2, axis=1))
        target_power[start:stop] = 0.5 * harmonic_amp[start:stop] ** 2

    off_target = np.maximum(total_power - target_power, 0.0)
    total_sum = float(np.sum(total_power))
    record = {
        "schema_version": SCHEMA_VERSION,
        "status": "EVALUATED",
        "branch": branch,
        "population": asdict(population),
        "time_base": "physical_seconds",
        "n_timesteps": int(traj.shape[1]),
        "sample_span_s": float(t[-1] - t[0]),
        "target_frequency_hz": float(f0_hz),
        "metric_families": {
            "canonical_displacement": {
                "units": "m",
                "rms": _summary(canonical_rms),
                "maximum": _summary(canonical_max),
            },
            "mean_anchored_displacement": {
                "units": "m",
                "rms": _summary(mean_rms),
            },
            "maximum_excursion": {
                "units": "m",
                "reference_position": "temporal_mean_xyz",
                "values": _summary(maximum_excursion),
            },
            "target_band_harmonic_amplitude": {
                "units": "m",
                "frequency_hz": float(f0_hz),
                "values": _summary(harmonic_amp),
            },
        },
        "spectrum": {
            "units": "m^2",
            "mean_total_temporal_power": float(np.mean(total_power)),
            "mean_target_band_power": float(np.mean(target_power)),
            "mean_off_target_residual_power": float(np.mean(off_target)),
            "target_band_fraction_of_total": float(np.sum(target_power) / total_sum) if total_sum > 0 else None,
        },
        # Internal arrays are returned for legacy reconciliation/suspect selection,
        # then removed before serialization by evaluate_trajectory_artifact.
        "_arrays": {
            "harmonic_amplitude": harmonic_amp,
            "maximum_excursion": maximum_excursion,
        },
    }
    return record


def _legacy_harmonic_amplitudes(trajectories: np.ndarray, legacy_times_s: np.ndarray, f0_hz: float) -> np.ndarray:
    """Reproduce W2's N_export/fps conversion without adopting it as physical."""

    t = np.asarray(legacy_times_s, dtype=np.float64)
    design = np.column_stack((np.ones_like(t), np.cos(2 * np.pi * f0_hz * t), np.sin(2 * np.pi * f0_hz * t)))
    pinv = np.linalg.pinv(design)
    out = np.empty(trajectories.shape[0], dtype=np.float64)
    for start in range(0, trajectories.shape[0], 2048):
        raw = np.asarray(trajectories[start : start + 2048], dtype=np.float64)
        coeff = np.stack([raw[:, :, axis] @ pinv.T for axis in range(3)], axis=2)
        out[start : start + raw.shape[0]] = np.sqrt(np.sum(coeff[:, 1, :] ** 2 + coeff[:, 2, :] ** 2, axis=1))
    return out


def stable_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Canonical JSON: stable key order and no timestamps or nonfinite numbers."""

    return (json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _base_artifact(path: Path, repo_root: Path) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": _display_path(path, repo_root),
        "exists": path.is_file(),
        "readable": False,
        "status": "MISSING",
        "size_bytes": None,
        "sha256": None,
    }
    if path.is_file():
        record["size_bytes"] = path.stat().st_size
        record["sha256"] = sha256_file(path)
    return record


def inspect_json_artifact(path: Path, repo_root: Path) -> tuple[dict[str, Any], Any | None]:
    record = _base_artifact(path, repo_root)
    if not path.is_file():
        return record, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        record["status"] = "UNREADABLE"
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record, None
    record.update(readable=True, status="READABLE", json_type=type(data).__name__)
    return record, data


def inspect_ply_artifact(path: Path, repo_root: Path) -> dict[str, Any]:
    record = _base_artifact(path, repo_root)
    if not path.is_file():
        return record
    try:
        with path.open("rb") as handle:
            header = handle.read(65536)
        end = header.find(b"end_header")
        if not header.startswith(b"ply") or end < 0:
            raise ValueError("Invalid or incomplete PLY header")
        text = header[:end].decode("ascii", errors="strict")
        vertices = next((int(line.split()[-1]) for line in text.splitlines() if line.startswith("element vertex ")), None)
        record.update(readable=True, status="READABLE", vertex_count=vertices)
    except Exception as exc:
        record["status"] = "UNREADABLE"
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def inspect_torch_artifact(path: Path, repo_root: Path) -> dict[str, Any]:
    """CPU-load a preserved local checkpoint solely to establish readability."""

    record = _base_artifact(path, repo_root)
    if not path.is_file():
        return record
    try:
        import torch

        value = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(value, Mapping):
            keys = sorted(str(key) for key in value.keys())
        else:
            keys = []
        record.update(readable=True, status="READABLE", loaded_type=type(value).__name__, top_level_keys=keys)
        del value
    except Exception as exc:
        record["status"] = "UNREADABLE"
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def inspect_video_artifact(path: Path, repo_root: Path) -> dict[str, Any]:
    record = _base_artifact(path, repo_root)
    record["physical_timing_source"] = "offsets.json; MP4 metadata is never authoritative"
    if not path.is_file():
        return record
    capture = None
    try:
        import cv2

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError("VideoCapture could not open artifact")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError("Could not decode first video frame")
        record.update(
            readable=True,
            status="READABLE",
            container_frame_count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            container_fps_diagnostic_only=float(capture.get(cv2.CAP_PROP_FPS)),
            first_frame_shape=list(frame.shape),
        )
    except Exception as exc:
        record["status"] = "UNREADABLE"
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if capture is not None:
            capture.release()
    return record


def _latest_iteration_dir(train_out: Path) -> Path | None:
    candidates = []
    for path in train_out.glob("point_cloud/iteration_*"):
        try:
            candidates.append((int(path.name.rsplit("_", 1)[1]), path))
        except ValueError:
            continue
    return max(candidates, default=(0, None), key=lambda item: item[0])[1]


def _find_seeds(value: Any, prefix: str = "resolved_config") -> dict[str, Any]:
    found: dict[str, Any] = {}
    if isinstance(value, Mapping):
        for key, child in value.items():
            path = f"{prefix}.{key}"
            if key in {"seed", "rng_seed", "random_seed"}:
                found[path] = child
            found.update(_find_seeds(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.update(_find_seeds(child, f"{prefix}[{index}]"))
    return found


def _git_revision(repo_root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo_root, check=True, capture_output=True, text=True, encoding="utf-8"
        ).stdout.strip()

    try:
        revision = run("rev-parse", "HEAD")
        dirty = bool(run("status", "--porcelain"))
        return {"revision": revision, "dirty": dirty, "error": None}
    except Exception as exc:
        return {"revision": None, "dirty": None, "error": f"{type(exc).__name__}: {exc}"}


def _reconstruct_optical(
    legacy: Mapping[str, Any] | None,
    *,
    capture_frame_count: int,
) -> dict[str, Any]:
    if legacy is None:
        return {
            "status": "INCONCLUSIVE",
            "reason": "eval_w2.json missing or unreadable",
            "patches": [],
            "summary": {},
        }
    f0_hz = float(legacy["target_frequency_hz"])
    patch_records: list[dict[str, Any]] = []
    reproduction_deltas: list[dict[str, Any]] = []
    for camera_id in sorted(legacy.get("cameras", {})):
        camera = legacy["cameras"][camera_id]
        for patch_name in ("rotor_patch", "housing_patch"):
            legacy_patch = camera.get(patch_name)
            if legacy_patch is None:
                continue
            real = _legacy_fit_to_phasor(legacy_patch, "real", f0_hz)
            render = _legacy_fit_to_phasor(legacy_patch, "render", f0_hz)
            comparison = compare_optical_fits(real, render)
            sample_count = int(camera.get("sample_count", 0))
            record = {
                "schema_version": SCHEMA_VERSION,
                "camera_id": camera_id,
                "patch": patch_name.removesuffix("_patch"),
                "measurement_origin": "legacy_w2_serialized_amplitude_phase",
                "branch": "combined",
                "population": {
                    "label": "optical_patch_not_gaussian_population",
                    "stable_identity_available": False,
                },
                "time_base": "physical_seconds_from_offsets_json",
                "target_frequency_hz": f0_hz,
                "real_phasor": real,
                "render_phasor": render,
                "comparison": comparison,
                "real_r2": None if real is None else real["r2"],
                "render_r2": None if render is None else render["r2"],
                "visibility": None,
                "visibility_status": "not_serialized_by_legacy_w2",
                "sample_count": sample_count,
                "temporal_coverage": float(sample_count / capture_frame_count) if capture_frame_count else None,
                "legacy_status": legacy_patch.get("status"),
                "legacy_rejection_reasons": legacy_patch.get("rejection_reasons", []),
                "provenance_limitations": [
                    "Patch center/ROI coordinates are not serialized.",
                    "The exact historical tracker source hash is not serialized.",
                    "This is reconciliation of stored tracks, not an independent retrack.",
                ],
            }
            patch_records.append(record)
            for legacy_key, current_key in (
                ("amp_ratio", "amplitude_ratio"),
                ("phase_err_deg", "absolute_phase_error_deg"),
                ("phase_time_err_ms", "signed_time_error_ms"),
                ("complex_vector_err", "complex_vector_error"),
            ):
                old_value = legacy_patch.get(legacy_key)
                new_value = comparison.get(current_key)
                if old_value is not None and new_value is not None:
                    reproduction_deltas.append({
                        "camera_id": camera_id,
                        "patch": patch_name,
                        "metric": legacy_key,
                        "absolute_delta": float(abs(float(old_value) - float(new_value))),
                    })

    per_patch: dict[str, Any] = {}
    for patch_name in ("rotor", "housing"):
        selected = [record for record in patch_records if record["patch"] == patch_name]
        ratios = [r["comparison"]["amplitude_ratio"] for r in selected if r["comparison"]["amplitude_ratio"] is not None]
        phases = [r["comparison"]["absolute_phase_error_deg"] for r in selected if r["comparison"]["absolute_phase_error_deg"] is not None]
        per_patch[patch_name] = {
            "PASS": sum(r["comparison"]["status"] == "PASS" for r in selected),
            "FAIL": sum(r["comparison"]["status"] == "FAIL" for r in selected),
            "INCONCLUSIVE": sum(r["comparison"]["status"] == "INCONCLUSIVE" for r in selected),
            "amplitude_ratio_distribution": _summary(np.asarray(ratios)) if ratios else None,
            "absolute_phase_error_deg_distribution": _summary(np.asarray(phases)) if phases else None,
            "note": "Distributions are diagnostic and include tracks that are INCONCLUSIVE for quality.",
        }
    statuses = [record["comparison"]["status"] for record in patch_records]
    if "FAIL" in statuses:
        verdict = "FAIL"
    elif statuses.count("PASS") >= 2:
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE"
    psnr = [float(c["psnr_db"]) for c in legacy.get("cameras", {}).values() if c.get("psnr_db") is not None]
    ssim = [float(c["ssim"]) for c in legacy.get("cameras", {}).values() if c.get("ssim") is not None]
    return {
        "schema_version": SCHEMA_VERSION,
        "status": verdict,
        "protocol": HISTORICAL_PROTOCOL,
        "patches": patch_records,
        "summary": {
            "per_patch": per_patch,
            "passing_patch_count": statuses.count("PASS"),
            "failing_patch_count": statuses.count("FAIL"),
            "inconclusive_patch_count": statuses.count("INCONCLUSIVE"),
            "photometric": {
                "mean_psnr_db": float(np.mean(psnr)) if psnr else None,
                "mean_ssim": float(np.mean(ssim)) if ssim else None,
                "camera_count": len(psnr),
                "aggregation": "unweighted mean over all cameras with serialized image metrics",
                "legacy_valid_camera_mean_psnr_db": legacy.get("multi_camera_summary", {}).get("mean_psnr_db"),
                "split": "legacy_all_available_views; held-out-only status not established",
            },
        },
        "legacy_metric_reproduction": {
            "maximum_absolute_delta": max((d["absolute_delta"] for d in reproduction_deltas), default=None),
            "comparisons": reproduction_deltas,
        },
    }


def _legacy_optical_reconciliation(legacy: Mapping[str, Any] | None) -> dict[str, Any]:
    if legacy is None:
        return {"status": "INCONCLUSIVE", "reason": "eval_w2.json missing or unreadable"}
    summary = legacy.get("multi_camera_summary", {})
    selected: list[tuple[str, Mapping[str, Any]]] = []
    for camera_id, camera in legacy.get("cameras", {}).items():
        housing = camera.get("housing_patch")
        rotor = camera.get("rotor_patch")
        patch = housing if housing and not str(housing.get("status", "")).startswith("REJECTED") else rotor
        if patch and not str(patch.get("status", "")).startswith("REJECTED"):
            selected.append((camera_id, patch))
    ratios = [float(p["amp_ratio"]) for _, p in selected if p.get("amp_ratio") is not None]
    phases = [float(p["phase_err_deg"]) for _, p in selected if p.get("phase_err_deg") is not None]
    vectors = [float(p["complex_vector_err"]) for _, p in selected if p.get("complex_vector_err") is not None]
    # Use the stored phase residual in degrees for the circular aggregate, not time error.
    signed_phase = []
    for _, patch in selected:
        if patch.get("phase_err_deg") is not None and patch.get("phase_time_err_ms") is not None:
            sign = 1.0 if float(patch["phase_time_err_ms"]) >= 0 else -1.0
            signed_phase.append(math.radians(sign * float(patch["phase_err_deg"])))
    reproduced = {
        "valid_cameras_count": len(selected),
        "mean_amp_ratio": float(np.mean(ratios)) if ratios else None,
        "mean_phase_err_deg": float(np.mean(phases)) if phases else None,
        "mean_complex_vector_err": float(np.mean(vectors)) if vectors else None,
        "circular_mean_phase_err_deg": float(math.degrees(math.atan2(np.mean(np.sin(signed_phase)), np.mean(np.cos(signed_phase))))) if signed_phase else None,
    }
    deltas = {
        key: float(abs(float(summary[key]) - float(value)))
        for key, value in reproduced.items()
        if summary.get(key) is not None and value is not None
    }
    inconsistencies: list[str] = []
    if legacy.get("overall_verdict") == "FAIL_PHASE":
        mean_phase = summary.get("mean_phase_err_deg")
        if mean_phase is not None and float(mean_phase) <= 45.0:
            inconsistencies.append(
                f"Stored FAIL_PHASE contradicts mean absolute phase residual {float(mean_phase):.6f} deg <= 45 deg."
            )
    if legacy.get("overall_verdict") == "PASS" and int(summary.get("passing_cameras_count", 0)) < 1:
        inconsistencies.append("Stored PASS has no passing cameras.")
    return {
        "status": "INCONSISTENT" if inconsistencies else "REPRODUCED",
        "stored_verdict": legacy.get("overall_verdict"),
        "stored_explanation": legacy.get("verdict_explanation"),
        "stored_verdict_is_not_w8_physical_verdict": True,
        "selected_legacy_camera_ids": [camera_id for camera_id, _ in selected],
        "reproduced_summary": reproduced,
        "absolute_deltas": deltas,
        "inconsistencies": inconsistencies,
        "note": "Signed circular mean is diagnostic only; absolute per-view residuals remain authoritative.",
    }


def _unavailable_branch(branch: str, reason: str, population: Population) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "INCONCLUSIVE",
        "branch": branch,
        "population": asdict(population),
        "metric_families": None,
        "reason": reason,
    }


def _static_branch(population: Population, f0_hz: float) -> dict[str, Any]:
    zero = _summary(np.zeros(population.count, dtype=np.float64))
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "EVALUATED_ANALYTIC_STATIC",
        "branch": "canonical",
        "population": asdict(population),
        "time_base": "not_dynamic",
        "target_frequency_hz": float(f0_hz),
        "metric_families": {
            "canonical_displacement": {"units": "m", "rms": zero, "maximum": zero},
            "mean_anchored_displacement": {"units": "m", "rms": zero},
            "maximum_excursion": {"units": "m", "reference_position": "temporal_mean_xyz", "values": zero},
            "target_band_harmonic_amplitude": {"units": "m", "frequency_hz": float(f0_hz), "values": zero},
        },
        "spectrum": {
            "units": "m^2",
            "mean_total_temporal_power": 0.0,
            "mean_target_band_power": 0.0,
            "mean_off_target_residual_power": 0.0,
            "target_band_fraction_of_total": None,
        },
    }


def _suspect_trajectories(
    arrays: Mapping[str, np.ndarray],
    canonical_xyz: np.ndarray,
    opacity: np.ndarray | None,
    gaussian_ids: np.ndarray | None,
    *,
    scale: np.ndarray | None = None,
    responsibilities: np.ndarray | None = None,
    null_responsibility: np.ndarray | None = None,
    parent_ids: np.ndarray | None = None,
    creation_iteration: np.ndarray | None = None,
    existed_before_component_init: np.ndarray | None = None,
    count: int = 10,
) -> list[dict[str, Any]]:
    harmonic = arrays["harmonic_amplitude"]
    order = np.argsort(-harmonic, kind="stable")[:count]
    suspects = []
    for index in order:
        parent_id = None if parent_ids is None or not str(parent_ids[index]) else str(parent_ids[index])
        created = None if creation_iteration is None or int(creation_iteration[index]) < 0 else int(creation_iteration[index])
        existed = (
            None
            if existed_before_component_init is None or int(existed_before_component_init[index]) < 0
            else bool(existed_before_component_init[index])
        )
        missing = ["visibility", "camera_projections"]
        if parent_id is None:
            missing.append("parent_id")
        if created is None:
            missing.append("creation_iteration")
        if scale is None:
            missing.append("scale")
        if responsibilities is None:
            missing.append("responsibilities")
        suspects.append({
            "array_index": int(index),
            "stable_id": None if gaussian_ids is None else str(gaussian_ids[index]),
            "stable_id_status": (
                "unavailable; array_index is not a cross-run identity"
                if gaussian_ids is None
                else "checkpoint_scoped; not a persistent training ID or cross-run match"
            ),
            "parent_id": parent_id,
            "creation_iteration": created,
            "existed_before_component_init": existed,
            "canonical_xyz": [float(v) for v in canonical_xyz[index]],
            "opacity": None if opacity is None else float(opacity[index]),
            "scale": None if scale is None else [float(v) for v in scale[index]],
            "visibility": None,
            "responsibilities": None if responsibilities is None else [float(v) for v in responsibilities[index]],
            "null_responsibility": (
                None
                if null_responsibility is None
                else float(np.asarray(null_responsibility[index]).reshape(-1)[0])
            ),
            "camera_projections": None,
            "target_band_harmonic_amplitude_m": float(harmonic[index]),
            "maximum_excursion_m": float(arrays["maximum_excursion"][index]),
            "missing_provenance": missing,
        })
    return suspects


def evaluate_trajectory_artifact(
    path: Path,
    *,
    repo_root: Path,
    legacy: Mapping[str, Any] | None,
    capture_n_frames: int,
    capture_fps: float,
    f0_hz: float = DEFAULT_F0_HZ,
) -> tuple[dict[str, Any], dict[str, Any]]:
    artifact = _base_artifact(path, repo_root)
    evaluation: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "INCONCLUSIVE",
        "time_base": "normalized_capture_duration (declared by extract_trajectories.py contract)",
        "capture_clock": duration_conventions(capture_n_frames, capture_fps),
        "branches": [],
        "matched_identity_comparisons": {
            "status": "INCONCLUSIVE",
            "reason": "No explicit stable-ID match table across runs.",
        },
    }
    if not path.is_file():
        artifact["error"] = "trajectories.npz not found"
        evaluation["reason"] = artifact["error"]
        return artifact, evaluation
    try:
        with np.load(path, allow_pickle=False) as data:
            keys = sorted(data.files)
            required = {"traj", "canonical_xyz", "times"}
            if not required.issubset(keys):
                raise ValueError(f"Missing required NPZ arrays: {sorted(required - set(keys))}")

            def scalar(name: str, default: Any = None) -> Any:
                return data[name].item() if name in keys and data[name].ndim == 0 else default

            traj = data["traj"]
            canonical = data["canonical_xyz"]
            raw_times = data["times"]
            opacity = data["opacity"].reshape(-1) if "opacity" in keys else None
            gaussian_ids = data["gaussian_ids"] if "gaussian_ids" in keys else None
            scale = data["scale"] if "scale" in keys else None
            responsibilities = data["responsibilities"] if "responsibilities" in keys else None
            null_responsibility = data["null_responsibility"] if "null_responsibility" in keys else None
            parent_ids = data["parent_ids"] if "parent_ids" in keys else None
            creation_iteration = data["creation_iteration"] if "creation_iteration" in keys else None
            existed_before = data["existed_before_component_init"] if "existed_before_component_init" in keys else None
            physical_stored = data["physical_times_s"] if "physical_times_s" in keys else None
            time_base = str(scalar("time_base", "normalized_capture_duration"))
            parent_status = str(scalar("parent_provenance_status", "not serialized"))
            stable_id_status = str(scalar("stable_id_status", "not serialized"))
            checkpoint_sha256 = scalar("point_cloud_sha256")
            branch_arrays = {
                branch: data[f"traj_{branch}"]
                for branch in ("hexplane_only", "component_only")
                if f"traj_{branch}" in keys
            }
            has_branch_export = len(branch_arrays) == 2
            branch_identity_verified = bool(scalar("branch_identity_verified", False))
            branch_identity_atol = float(scalar("branch_decomposition_atol", 2e-6))
            stored_n = scalar("capture_frame_count")
            stored_fps = scalar("capture_fps")
            artifact["arrays"] = {
                key: {"shape": list(data[key].shape), "dtype": str(data[key].dtype)} for key in keys
            }
        if traj.ndim != 3 or traj.shape[2] != 3 or canonical.shape != (traj.shape[0], 3):
            raise ValueError(f"Invalid trajectory/canonical shapes: {traj.shape}, {canonical.shape}")
        n = traj.shape[0]
        if opacity is not None and opacity.shape != (n,):
            raise ValueError("Opacity population does not match trajectories")
        if gaussian_ids is not None and (
            gaussian_ids.shape != (n,) or len(set(gaussian_ids.tolist())) != n
        ):
            raise ValueError("Gaussian IDs must be unique and match the trajectory population")
        for name, values in (("scale", scale), ("responsibilities", responsibilities), ("null responsibility", null_responsibility)):
            if values is not None and values.shape[0] != n:
                raise ValueError(f"{name} population does not match trajectories")
        for branch, values in branch_arrays.items():
            if values.shape != traj.shape:
                raise ValueError(f"{branch} shape {values.shape} does not match combined {traj.shape}")
        if not np.all(np.isfinite(traj)) or not np.all(np.isfinite(canonical)) or not np.all(np.isfinite(raw_times)):
            raise ValueError("Nonfinite trajectory, canonical position, or timestamp")
        capture_duration = capture_n_frames / capture_fps
        physical_times = resolve_physical_times(
            raw_times,
            time_base=time_base,
            fps=capture_fps,
            duration_s=capture_duration,
        )
        if physical_stored is not None:
            if stored_n is None or stored_fps is None:
                raise ValueError("Explicit physical times require capture frame count and fps metadata")
            if int(stored_n) != capture_n_frames or not math.isclose(float(stored_fps), capture_fps, rel_tol=0, abs_tol=1e-12):
                raise ValueError("W9 export capture clock does not match authoritative offsets.json")
            if not np.allclose(physical_stored, physical_times, rtol=0, atol=1e-9):
                raise ValueError("Stored physical times disagree with normalized capture timing")
            physical_times = np.asarray(physical_stored, dtype=np.float64)
        max_branch_error = None
        if has_branch_export and branch_identity_verified:
            max_branch_error = 0.0
            for start in range(0, n, 2048):
                stop = min(start + 2048, n)
                expected = (
                    branch_arrays["hexplane_only"][start:stop].astype(np.float64)
                    + branch_arrays["component_only"][start:stop].astype(np.float64)
                    - canonical[start:stop, None, :].astype(np.float64)
                )
                error = float(np.max(np.abs(traj[start:stop].astype(np.float64) - expected)))
                max_branch_error = max(max_branch_error, error)
            if max_branch_error > branch_identity_atol:
                raise ValueError(f"W9 branch decomposition identity failed: {max_branch_error} > {branch_identity_atol}")
        artifact.update(
            readable=True,
            status="READABLE",
            raw_time_base=time_base,
            raw_times_min=float(np.min(raw_times)),
            raw_times_max=float(np.max(raw_times)),
            physical_times_min_s=float(np.min(physical_times)),
            physical_times_max_s=float(np.max(physical_times)),
            stable_ids_available=gaussian_ids is not None,
            stable_id_status=stable_id_status,
            parent_provenance_available=bool(parent_status == "available"),
            branch_identity_verified=branch_identity_verified,
            branch_decomposition_max_abs_error=max_branch_error,
            point_cloud_sha256=checkpoint_sha256,
        )
        evaluation["time_base"] = time_base
        digest = _stable_id_digest(gaussian_ids)
        full = Population(
            label="full",
            count=n,
            filter_definition="all trajectory rows; no opacity or visibility rejection",
            stable_id_sha256=digest,
            parent_provenance=parent_status,
        )
        combined = evaluate_trajectory_population(
            traj, canonical, physical_times, f0_hz=f0_hz, branch="combined", population=full
        )
        arrays = combined.pop("_arrays")
        evaluation["branches"].append(combined)
        evaluation["branches"].append(_static_branch(full, f0_hz))
        for branch in ("hexplane_only", "component_only"):
            if branch in branch_arrays:
                record = evaluate_trajectory_population(
                    branch_arrays[branch], canonical, physical_times, f0_hz=f0_hz, branch=branch, population=full
                )
                record.pop("_arrays")
                evaluation["branches"].append(record)
            else:
                evaluation["branches"].append(_unavailable_branch(
                    branch,
                    f"No frozen {branch} trajectory export exists; combined output is not substituted.",
                    full,
                ))
        if opacity is not None:
            mask = opacity >= 0.1
            filtered = Population(
                label="diagnostic_opacity_ge_0_1",
                count=int(np.sum(mask)),
                filter_definition="opacity >= 0.1; diagnostic only, never a replacement for full population",
                stable_id_sha256=_stable_id_digest(None if gaussian_ids is None else gaussian_ids[mask]),
                parent_provenance=parent_status,
            )
            if filtered.count:
                filtered_record = evaluate_trajectory_population(
                    traj[mask], canonical[mask], physical_times, f0_hz=f0_hz, branch="combined", population=filtered
                )
                filtered_record.pop("_arrays")
                evaluation["branches"].append(filtered_record)
            else:
                evaluation["branches"].append(_unavailable_branch("combined", "Opacity filter selected zero rows.", filtered))
        evaluation["suspect_trajectories"] = _suspect_trajectories(
            arrays,
            canonical,
            opacity,
            gaussian_ids,
            scale=scale,
            responsibilities=responsibilities,
            null_responsibility=null_responsibility,
            parent_ids=parent_ids,
            creation_iteration=creation_iteration,
            existed_before_component_init=existed_before,
        )
        evaluation["population_provenance"] = {
            "n_gaussians": n,
            "array_index_is_stable_cross_run_id": False,
            "stable_ids_available": gaussian_ids is not None,
            "stable_id_status": stable_id_status,
            "parent_creation_provenance_available": bool(parent_status == "available"),
            "densified_children_separable": False,
            "matched_population_available": False,
            "point_cloud_sha256": checkpoint_sha256,
            "branch_identity_verified": branch_identity_verified,
            "branch_decomposition_max_abs_error": max_branch_error,
        }
        evaluation["status"] = "EVALUATED" if has_branch_export else "EVALUATED_WITH_INCONCLUSIVE_BRANCHES"

        export_duration = float(traj.shape[1] / capture_fps)
        export_times = resolve_physical_times(
            raw_times,
            time_base="normalized_capture_duration",
            fps=capture_fps,
            duration_s=export_duration,
        )
        stored = None if has_branch_export or legacy is None else legacy.get("trajectory_3d")
        candidate_specs = (
            (
                "normalized_sequence_cycles",
                np.asarray(raw_times, dtype=np.float64),
                f0_hz,
                float(f0_hz / capture_duration),
                "5.690745 cycles over normalized [0,1) sequence; not 5.690745 physical Hz",
            ),
            (
                "export_duration_physical_hz",
                export_times,
                f0_hz,
                f0_hz,
                "W2 v1 auto-conversion using N_export/fps, then a physical-Hz fit",
            ),
        )
        candidates: dict[str, Any] = {}
        for candidate_id, candidate_times, candidate_frequency, equivalent_hz, description in candidate_specs:
            candidate_summary = _summary(_legacy_harmonic_amplitudes(traj, candidate_times, candidate_frequency))
            deltas = {}
            if stored:
                for old_key, new_key in (("p50_amp", "p50"), ("p90_amp", "p90"), ("p99_amp", "p99"), ("max_amp", "max")):
                    if stored.get(old_key) is not None:
                        deltas[old_key] = float(abs(float(stored[old_key]) - float(candidate_summary[new_key])))
            candidates[candidate_id] = {
                "description": description,
                "fit_frequency_in_supplied_coordinate": float(candidate_frequency),
                "equivalent_physical_frequency_hz": equivalent_hz,
                "reproduced_harmonic_amplitude_m": candidate_summary,
                "absolute_deltas_from_stored": deltas,
                "maximum_absolute_delta_from_stored": max(deltas.values(), default=None),
            }
        if stored:
            selected_id = min(
                candidates,
                key=lambda key: candidates[key]["maximum_absolute_delta_from_stored"]
                if candidates[key]["maximum_absolute_delta_from_stored"] is not None
                else float("inf"),
            )
            selected_delta = candidates[selected_id]["maximum_absolute_delta_from_stored"]
            identification = "REPRODUCED" if selected_delta is not None and selected_delta <= 1e-7 else "UNMATCHED"
        else:
            selected_id = "export_duration_physical_hz"
            identification = "NOT_STORED"
        selected = candidates[selected_id]
        selected_summary = selected["reproduced_harmonic_amplitude_m"]
        physical_summary = combined["metric_families"]["target_band_harmonic_amplitude"]["values"]
        physical_deltas = {
            key: float(abs(float(physical_summary[key]) - float(selected_summary[key])))
            for key in ("p50", "p90", "p99", "max")
        }
        evaluation["legacy_reconciliation"] = {
            "branch_export_artifact": has_branch_export,
            "legacy_definition": selected_id,
            "stored_metric_identification_status": identification,
            "legacy_time_base": "ambiguous_in_original_schema; candidates reproduced from declared normalized NPZ time",
            "legacy_export_duration_s": export_duration,
            "physical_capture_duration_s": float(capture_duration),
            "original_schema_superseded": True,
            "superseded_for_physical_comparison": any(delta > 1e-7 for delta in physical_deltas.values()),
            "reproduced_harmonic_amplitude_m": selected_summary,
            "stored_trajectory_metrics_present": stored is not None,
            "absolute_deltas": selected["absolute_deltas_from_stored"],
            "physical_versus_legacy_p50_ratio": (
                float(physical_summary["p50"] / selected_summary["p50"])
                if selected_summary["p50"] else None
            ),
            "physical_equivalence_absolute_deltas": physical_deltas,
            "candidate_definitions": candidates,
        }
    except Exception as exc:
        artifact["status"] = "UNREADABLE"
        artifact["readable"] = False
        artifact["error"] = f"{type(exc).__name__}: {exc}"
        evaluation["status"] = "INCONCLUSIVE"
        evaluation["reason"] = artifact["error"]
    return artifact, evaluation


def evaluate_run(
    label: str,
    run_id: str,
    *,
    repo_root: Path,
    current_revision: Mapping[str, Any],
) -> dict[str, Any]:
    run_dir = repo_root / "runs" / run_id
    manifest_record, manifest = inspect_json_artifact(run_dir / "manifest.json", repo_root)
    config_record, config = inspect_json_artifact(run_dir / "config_snapshot.json", repo_root)
    if config is None and manifest is not None:
        config = manifest.get("resolved_config")
    offsets_record, offsets = inspect_json_artifact(repo_root / "data/multipleview/turbine_r1_missing_6/offsets.json", repo_root)
    capture_n_frames = int((offsets or {}).get("frame_count", 261))
    capture_fps = float((offsets or {}).get("fps", DEFAULT_FPS))
    eval_record, legacy = inspect_json_artifact(run_dir / "eval_w2.json", repo_root)
    learned_record, learned = inspect_json_artifact(run_dir / "train_out/learned_offsets.json", repo_root)
    curves_record, curves = inspect_json_artifact(run_dir / "train_out/training_curves.json", repo_root)
    components_path = run_dir / "train_out/motion_components_state.json"
    components_record, components = inspect_json_artifact(components_path, repo_root)
    use_components = bool((config or {}).get("optim", {}).get("use_motion_components", False))
    if not components_path.exists() and not use_components:
        components_record["status"] = "NOT_APPLICABLE_NO_COMPONENT_BRANCH"

    train_out = run_dir / "train_out"
    iteration_dir = _latest_iteration_dir(train_out)
    checkpoint_records: dict[str, Any] = {}
    if iteration_dir is None:
        for name in ("deformation.pth", "point_cloud.ply"):
            checkpoint_records[name] = _base_artifact(train_out / "point_cloud/missing" / name, repo_root)
    else:
        checkpoint_records["deformation.pth"] = inspect_torch_artifact(iteration_dir / "deformation.pth", repo_root)
        checkpoint_records["point_cloud.ply"] = inspect_ply_artifact(iteration_dir / "point_cloud.ply", repo_root)
        component_checkpoint = iteration_dir / "motion_components.pth"
        if component_checkpoint.exists() or use_components:
            checkpoint_records["motion_components.pth"] = inspect_torch_artifact(component_checkpoint, repo_root)

    branch_trajectory_path = repo_root / "runs/w9_branch_exports" / run_id / "branch_trajectories.npz"
    trajectory_path = branch_trajectory_path if branch_trajectory_path.is_file() else run_dir / "trajectories.npz"
    trajectory_record, trajectory_eval = evaluate_trajectory_artifact(
        trajectory_path,
        repo_root=repo_root,
        legacy=legacy,
        capture_n_frames=capture_n_frames,
        capture_fps=capture_fps,
    )
    video_record = inspect_video_artifact(train_out / "video/ours_15000/video_rgb.mp4", repo_root)
    render_stage = (manifest or {}).get("stages", {}).get("render.default", {})
    render_status = render_stage.get("status", "missing")
    optical_readiness = "READY" if render_status == "success" and video_record["readable"] else "INCONCLUSIVE"
    optical_reasons = []
    if render_status != "success":
        optical_reasons.append(f"manifest render.default status is {render_status!r}, not 'success'")
    if not video_record["readable"]:
        optical_reasons.append("render video is missing or unreadable")
    if legacy is None:
        optical_reasons.append("legacy optical evaluation is missing or unreadable")

    required_records = [manifest_record, eval_record, learned_record, curves_record, trajectory_record, video_record]
    required_records.extend(checkpoint_records.values())
    if use_components:
        required_records.append(components_record)
    artifact_readiness = "READY" if all(record["readable"] for record in required_records) else "INCONCLUSIVE"

    component_summary = None
    if components:
        component_summary = {
            "is_active": components.get("is_active"),
            "components": [
                {
                    "effective_amplitude_m": component.get("effective_amplitude_m"),
                    "max_amplitude_m": component.get("max_amplitude_m"),
                    "base_frequency_hz": component.get("base_frequency_hz"),
                    "effective_frequency_hz": component.get("effective_frequency_hz"),
                    "duration_s": component.get("duration_s"),
                }
                for component in components.get("components", [])
            ],
            "ground_truth_status": "learned prior-controlled parameter; not ground truth",
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "evaluator": {
            "version": EVALUATOR_VERSION,
            "source": "scripts/eval_w8_frozen.py",
            "source_sha256": sha256_file(Path(__file__).resolve()),
            "current_revision": dict(current_revision),
        },
        "label": label,
        "run_id": run_id,
        "interpretation": RUN_CONDITIONS.get(label, {}).get("interpretation"),
        "run_provenance": {
            "training_git_revision": (manifest or {}).get("git_sha") or (manifest or {}).get("provenance", {}).get("git_revision"),
            "training_git_dirty": (manifest or {}).get("git_dirty"),
            "manifest_status": (manifest or {}).get("status"),
            "random_seeds": _find_seeds(config or {}),
            "resolved_config": config,
            "config_snapshot_artifact": config_record,
        },
        "artifact_readiness": {
            "status": artifact_readiness,
            "optical_status": optical_readiness,
            "optical_reasons": optical_reasons,
            "render_default_manifest_status": render_status,
            "manifest": manifest_record,
            "eval_w2": eval_record,
            "learned_offsets": learned_record,
            "training_curves": curves_record,
            "motion_components_state": components_record,
            "offsets": offsets_record,
            "checkpoints": checkpoint_records,
            "trajectories": trajectory_record,
            "render_video": video_record,
        },
        "motion_component_state": component_summary,
        "optical_reconciliation": _reconstruct_optical(legacy, capture_frame_count=capture_n_frames),
        "legacy_optical_reconciliation": _legacy_optical_reconciliation(legacy),
        "trajectory_evaluation": trajectory_eval,
        "learned_offsets_summary": {
            "available": learned is not None,
            "note": "Learned camera offsets are reconstruction parameters, not ground-truth timing.",
        },
        "training_curves_summary": {
            "available": curves is not None,
            "top_level_keys": sorted(curves.keys()) if isinstance(curves, Mapping) else [],
        },
        "w9_quantitative_blockers": [
            "No explicit stable-ID matched population across runs.",
            "Legacy optical records omit exact patch geometry, tracker source hash, and visibility.",
        ] + (
            []
            if trajectory_eval.get("status") == "EVALUATED"
            else ["No frozen component-only and HexPlane-only trajectory exports for the full population."]
        ) + (["Render readiness is unresolved for this run."] if optical_readiness != "READY" else []),
    }


def _run_summary(run: Mapping[str, Any]) -> dict[str, Any]:
    trajectory = run["trajectory_evaluation"]
    combined = next(
        (b for b in trajectory.get("branches", []) if b.get("branch") == "combined" and b.get("population", {}).get("label") == "full"),
        None,
    )
    harmonic = None
    if combined and combined.get("metric_families"):
        harmonic = combined["metric_families"]["target_band_harmonic_amplitude"]["values"]
    return {
        "label": run["label"],
        "run_id": run["run_id"],
        "artifact_readiness": run["artifact_readiness"]["status"],
        "optical_readiness": run["artifact_readiness"]["optical_status"],
        "render_default_status": run["artifact_readiness"]["render_default_manifest_status"],
        "w8_optical_verdict": run["optical_reconciliation"].get("status"),
        "legacy_optical_verdict": run["legacy_optical_reconciliation"].get("stored_verdict"),
        "legacy_optical_reconciliation_status": run["legacy_optical_reconciliation"].get("status"),
        "full_population_count": None if combined is None else combined["population"]["count"],
        "physical_target_band_harmonic_amplitude_m": harmonic,
        "w9_quantitative_blockers": run["w9_quantitative_blockers"],
    }


def build_markdown_report(summary: Mapping[str, Any], runs: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "# W8 frozen D0 evaluation and reconciliation",
        "",
        f"Evaluator: `{EVALUATOR_VERSION}`; schema: `{SCHEMA_VERSION}`.",
        "",
        "This is an artifact-only evaluation. No training, rendering, motion amplification, or baseline artifact modification was performed.",
        "Physical trajectory time uses `t_sec = t_normalized * 261 / 20.004025315610498` "
        f"({summary['capture']['duration_s_n_over_fps']:.15f} s capture duration).",
        "The first-to-last capture span is distinct at "
        f"{summary['capture']['first_to_last_span_s_n_minus_1_over_fps']:.15f} s. MP4 frame-rate metadata is not used as physical timing.",
        "",
        "## Run readiness and verdicts",
        "",
        "| Condition | Artifact readiness | Optical readiness | W8 optical | Stored W2 verdict | Full N | Physical harmonic p50 / p90 / p99 (mm) |",
        "|---|---|---|---|---|---:|---|",
    ]
    for run in runs:
        item = _run_summary(run)
        harmonic = item["physical_target_band_harmonic_amplitude_m"]
        values = "n/a" if not harmonic else " / ".join(f"{1000 * harmonic[key]:.6f}" for key in ("p50", "p90", "p99"))
        lines.append(
            f"| {run['label']} | {item['artifact_readiness']} | {item['optical_readiness']} ({item['render_default_status']}) | "
            f"{item['w8_optical_verdict']} | {item['legacy_optical_verdict']} | {item['full_population_count']} | {values} |"
        )
    lines.extend([
        "",
        "W8 optical verdicts use the historical reconciliation protocol: real and render `R² >= 0.50`, real amplitude at least 0.05 px, amplitude ratio 0.70–1.30, absolute phase residual at most 45°, and complex vector error at most 0.60. Metrics are retained for low-quality tracks, but those tracks are `INCONCLUSIVE`, never passes.",
        "",
        "## Reconciliation findings",
        "",
    ])
    for run in runs:
        trajectory = run["trajectory_evaluation"]
        legacy = trajectory.get("legacy_reconciliation", {})
        optical = run["legacy_optical_reconciliation"]
        lines.append(f"### {run['label']} — `{run['run_id']}`")
        lines.append("")
        if legacy:
            ratio = legacy.get("physical_versus_legacy_p50_ratio")
            ratio_text = "n/a" if ratio is None else f"{ratio:.6f}"
            definition = legacy.get("legacy_definition")
            selected = legacy.get("candidate_definitions", {}).get(definition, {})
            if legacy.get("branch_export_artifact"):
                lines.append(
                    "- New W9 branch export: legacy `eval_w2.json` metrics belong to the separate 160-sample baseline "
                    "and are not directly reproduced from this 261-sample artifact."
                )
                lines.append(
                    f"- Export duration and physical capture duration are both {legacy.get('physical_capture_duration_s'):.9f} s; "
                    "no legacy reproduction delta is claimed."
                )
            else:
                if legacy.get("stored_trajectory_metrics_present"):
                    lines.append(
                        f"- Stored trajectory definition: **{definition}** ({legacy.get('stored_metric_identification_status')}); "
                        f"{selected.get('description')}. Equivalent physical frequency: "
                        f"{selected.get('equivalent_physical_frequency_hz')} Hz."
                    )
                else:
                    lines.append("- No trajectory summary was stored in `eval_w2.json`; no legacy trajectory baseline is claimed for this run.")
                lines.append(
                    f"- Export duration was {legacy.get('legacy_export_duration_s'):.9f} s versus physical capture duration "
                    f"{legacy.get('physical_capture_duration_s'):.9f} s. The physical/reference-legacy p50 ratio is {ratio_text}. "
                    f"Numerically superseded for physical comparison: {legacy.get('superseded_for_physical_comparison')}."
                )
                deltas = legacy.get("absolute_deltas", {})
                lines.append(f"- Stored-trajectory reproduction absolute deltas: `{json.dumps(deltas, sort_keys=True)}`.")
        else:
            lines.append("- No stored legacy trajectory summary was available for reproduction.")
        lines.append(f"- Stored optical aggregate reconciliation: **{optical.get('status')}**.")
        for inconsistency in optical.get("inconsistencies", []):
            lines.append(f"- Stored-verdict inconsistency: {inconsistency}")
        patch_summary = run["optical_reconciliation"].get("summary", {}).get("per_patch", {})
        outcome_text = "; ".join(
            f"{name}: {counts['PASS']} PASS / {counts['FAIL']} FAIL / {counts['INCONCLUSIVE']} INCONCLUSIVE"
            for name, counts in patch_summary.items()
        )
        lines.append(f"- W8 per-patch optical outcomes — {outcome_text}.")
        if run["label"] == "E3-rerun":
            lines.extend([
                "",
                "| Housing camera | Real R² | Amplitude ratio | Absolute phase residual | W8 status |",
                "|---|---:|---:|---:|---|",
            ])
            for patch in run["optical_reconciliation"]["patches"]:
                if patch["patch"] == "housing" and not str(patch["legacy_status"]).startswith("REJECTED"):
                    comparison = patch["comparison"]
                    lines.append(
                        f"| {patch['camera_id']} | {patch['real_r2']:.6f} | {comparison['amplitude_ratio']:.6f} | "
                        f"{comparison['absolute_phase_error_deg']:.6f}° | {comparison['status']} |"
                    )
            lines.append("")
        photometric = run["optical_reconciliation"].get("summary", {}).get("photometric", {})
        stored_psnr = photometric.get("legacy_valid_camera_mean_psnr_db")
        stored_psnr_text = "n/a" if stored_psnr is None else f"{stored_psnr:.6f} dB"
        lines.append(
            f"- Legacy image metrics over all {photometric.get('camera_count')} available cameras (not established as held-out-only): "
            f"PSNR {photometric.get('mean_psnr_db')} dB; SSIM {photometric.get('mean_ssim')}. "
            f"Stored valid-camera PSNR: {stored_psnr_text}."
        )
        if run["motion_component_state"]:
            lines.append("- Motion-component amplitudes are learned, prior-controlled parameters and are not treated as ground truth.")
        lines.append("")
    lines.extend([
        "## Excluded ambiguous scratch diagnostics",
        "",
        "The previous scratch summaries are not authoritative W8 inputs: `full_ladder_audit.json` uses a noncanonical E3-active path, while `trajectory_3d_comparison.json` and `reconciled_audit_metrics.json` label the 64,890-Gaussian residual-L2 condition simply `E3`. The auxiliary E3 decomposition lacks frozen full-population branch arrays and is not substituted for them.",
        "",
        "## W9 gate",
        "",
        "**W9 quantitative conclusions remain blocked.** Checkpoint-scoped IDs enable within-checkpoint forensics, not cross-run matching; historical parent/creation provenance remains explicitly unknown.",
        "",
    ])
    for blocker in summary["w9_blockers"]:
        lines.append(f"- {blocker}")
    lines.extend([
        "",
        "Per-run JSON files contain resolved configs, artifact SHA-256 hashes and readability, branch/population labels, all optical phasors and per-view outcomes, full and diagnostic-filtered trajectory metrics, suspect-trajectory provenance gaps, and legacy reproduction deltas.",
        "",
    ])
    return "\n".join(lines)


def run_evaluation(repo_root: Path, output_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    repo_root = repo_root.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    revision = _git_revision(repo_root)
    runs = [
        evaluate_run(label, condition["run_id"], repo_root=repo_root, current_revision=revision)
        for label, condition in RUN_CONDITIONS.items()
    ]
    missing_branch_conditions = [
        run["label"] for run in runs if run["trajectory_evaluation"].get("status") != "EVALUATED"
    ]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "evaluator_source": "scripts/eval_w8_frozen.py",
        "evaluator_source_sha256": sha256_file(Path(__file__).resolve()),
        "current_revision": revision,
        "capture": duration_conventions(261, DEFAULT_FPS),
        "conditions": [_run_summary(run) for run in runs],
        "w9_branch_coverage": {
            run["label"]: run["trajectory_evaluation"].get("status") == "EVALUATED" for run in runs
        },
        "excluded_ambiguous_scratch_diagnostics": [
            "scratch/full_ladder_audit.json",
            "scratch/trajectory_3d_comparison.json",
            "scratch/reconciled_audit_metrics.json",
            "scratch/e3_active_decomposition.json",
        ],
        "w9_quantitative_status": "BLOCKED",
        "w9_blockers": [
            "No stable-ID matched Gaussian population across runs.",
            "Full-population component-only or HexPlane-only exports are missing for: " + ", ".join(missing_branch_conditions) + ".",
            "Incomplete optical patch/tracker/visibility provenance.",
            "E1b render.default remains marked running.",
        ],
    }
    for run in runs:
        (output_dir / f"{run['label']}.json").write_bytes(stable_json_bytes(run))
    (output_dir / "metric_definitions.json").write_bytes(stable_json_bytes(METRIC_DEFINITIONS))
    (output_dir / "summary.json").write_bytes(stable_json_bytes(summary))
    (output_dir / "report.md").write_text(build_markdown_report(summary, runs), encoding="utf-8", newline="\n")
    return summary, runs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs/w8_frozen_evaluation")
    args = parser.parse_args(argv)
    summary, _ = run_evaluation(args.repo_root, args.output_dir)
    print(f"W8 frozen evaluation written to {args.output_dir.resolve()}")
    print(f"W9 quantitative status: {summary['w9_quantitative_status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
