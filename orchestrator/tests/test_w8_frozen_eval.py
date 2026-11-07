"""Unit tests for the W8/T56 frozen artifact-only reconciliation layer."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import eval_w8_frozen as w8


def _optical_fit(amplitude: float, phase_deg: float, r2: float) -> dict[str, float]:
    z = amplitude * np.exp(1j * math.radians(phase_deg))
    return {
        "amplitude_px": amplitude,
        "phase_deg": phase_deg,
        "r2": r2,
        "z_real": float(z.real),
        "z_imag": float(z.imag),
        "f0_hz": w8.DEFAULT_F0_HZ,
    }


def test_physical_time_requires_explicit_base_and_capture_duration():
    normalized = np.array([0.0, 0.25, 0.5, 0.75])
    physical = w8.resolve_physical_times(
        normalized,
        time_base="normalized_capture_duration",
        fps=20.0,
        duration_s=13.0,
    )
    np.testing.assert_allclose(physical, [0.0, 3.25, 6.5, 9.75])
    with pytest.raises(ValueError, match="Ambiguous"):
        w8.resolve_physical_times(normalized, time_base="auto", fps=20.0, duration_s=13.0)
    with pytest.raises(ValueError, match="physical capture duration"):
        w8.resolve_physical_times(normalized, time_base="normalized_capture_duration", fps=20.0)


def test_duration_and_first_to_last_span_are_distinct():
    result = w8.duration_conventions(261, w8.DEFAULT_FPS)
    assert result["duration_s_n_over_fps"] == pytest.approx(13.04737401008606)
    assert result["first_to_last_span_s_n_minus_1_over_fps"] == pytest.approx(12.997384071350098, abs=1e-12)
    assert result["duration_s_n_over_fps"] > result["first_to_last_span_s_n_minus_1_over_fps"]


def test_nonuniform_timestamps_recover_known_phasor():
    f0 = w8.DEFAULT_F0_HZ
    times = np.array([0.013, 0.071, 0.129, 0.211, 0.257, 0.349, 0.401, 0.522, 0.618, 0.733, 0.801, 0.937, 1.041, 1.219, 1.307])
    amplitude = 0.37
    phase = math.radians(-42.0)
    signal = 1.2 + amplitude * np.cos(2 * np.pi * f0 * times + phase)
    fit = w8.fit_harmonic_phasor(signal, times, f0)
    assert fit["amplitude"] == pytest.approx(amplitude, abs=1e-12)
    assert fit["phase_deg"] == pytest.approx(-42.0, abs=1e-10)
    assert fit["r2"] == pytest.approx(1.0, abs=1e-12)
    assert fit["z_real"] == pytest.approx(amplitude * math.cos(phase), abs=1e-12)
    assert fit["z_imag"] == pytest.approx(amplitude * math.sin(phase), abs=1e-12)


def test_metric_families_are_separate_and_carry_branch_population():
    f0 = 2.0
    times = np.linspace(0.0, 2.0, 64, endpoint=False)
    trajectories = np.zeros((2, len(times), 3), dtype=np.float64)
    trajectories[:, :, 0] = 0.02 * np.cos(2 * np.pi * f0 * times)
    canonical = np.tile(np.array([1.0, 0.0, 0.0]), (2, 1))
    population = w8.Population("full", 2, "all rows")
    result = w8.evaluate_trajectory_population(
        trajectories,
        canonical,
        times,
        f0_hz=f0,
        branch="combined",
        population=population,
    )
    families = result["metric_families"]
    assert set(families) == {
        "canonical_displacement",
        "mean_anchored_displacement",
        "maximum_excursion",
        "target_band_harmonic_amplitude",
    }
    assert families["target_band_harmonic_amplitude"]["values"]["p50"] == pytest.approx(0.02, rel=1e-10)
    assert families["maximum_excursion"]["values"]["p50"] == pytest.approx(0.02, rel=1e-10)
    assert families["canonical_displacement"]["rms"]["p50"] > 1.0
    assert families["mean_anchored_displacement"]["rms"]["p50"] == pytest.approx(0.02 / math.sqrt(2), rel=1e-10)
    assert result["branch"] == "combined"
    assert result["population"]["label"] == "full"
    assert result["spectrum"]["target_band_fraction_of_total"] == pytest.approx(1.0, abs=1e-10)


def test_branch_and_population_labels_are_mandatory_and_incompatible_comparison_fails():
    with pytest.raises(ValueError, match="label is mandatory"):
        w8.Population("", 1, "all rows")
    with pytest.raises(ValueError, match="Matched populations"):
        w8.Population("matched", 1, "test", matched_identity=True)
    left = w8.Population("matched", 1, "test", stable_id_sha256="abc", matched_identity=True)
    right = w8.Population("matched", 1, "test", stable_id_sha256="abc", matched_identity=True)
    w8.ensure_comparable("combined", left, "combined", right)
    with pytest.raises(ValueError, match="Incompatible motion branches"):
        w8.ensure_comparable("combined", left, "component_only", right)
    with pytest.raises(ValueError, match="different stable identities"):
        w8.ensure_comparable(
            "combined",
            left,
            "combined",
            w8.Population("matched", 1, "test", stable_id_sha256="different", matched_identity=True),
        )
    with pytest.raises(ValueError, match="matched identities"):
        w8.ensure_comparable("combined", w8.Population("full", 1, "all"), "combined", right)


@pytest.mark.parametrize(
    ("real", "render", "reason"),
    [
        (_optical_fit(1.0, 0.0, 0.49), _optical_fit(1.0, 0.0, 1.0), "real_track_r2"),
        (_optical_fit(1.0, 0.0, 1.0), _optical_fit(1.0, 0.0, 0.49), "render_track_r2"),
        (_optical_fit(0.01, 0.0, 1.0), _optical_fit(0.01, 0.0, 1.0), "amplitude_below"),
        (None, _optical_fit(1.0, 0.0, 1.0), "missing_real"),
        (_optical_fit(1.0, 0.0, 1.0), None, "missing_render"),
    ],
)
def test_low_quality_divergent_or_missing_tracks_are_inconclusive(real, render, reason):
    result = w8.compare_optical_fits(real, render)
    assert result["status"] == "INCONCLUSIVE"
    assert any(reason in text for text in result["reasons"])


def test_nonfinite_track_is_inconclusive_and_amplitude_gate_is_frozen():
    divergent = _optical_fit(1.0, 0.0, 1.0)
    divergent["amplitude_px"] = float("nan")
    assert w8.compare_optical_fits(divergent, _optical_fit(1.0, 0.0, 1.0))["status"] == "INCONCLUSIVE"
    assert w8.compare_optical_fits(_optical_fit(1.0, 0.0, 1.0), _optical_fit(0.69, 0.0, 1.0))["status"] == "FAIL"
    assert w8.compare_optical_fits(_optical_fit(1.0, 0.0, 1.0), _optical_fit(1.31, 0.0, 1.0))["status"] == "FAIL"
    passing = w8.compare_optical_fits(_optical_fit(1.0, 10.0, 1.0), _optical_fit(1.0, -5.0, 1.0))
    assert passing["status"] == "PASS"
    assert passing["absolute_phase_error_deg"] == pytest.approx(15.0)
    assert passing["complex_vector_error"] == pytest.approx(2 * math.sin(math.radians(7.5)))


def test_artifact_hash_json_and_ply_readiness(tmp_path: Path):
    json_path = tmp_path / "artifact.json"
    json_path.write_text('{"value": 3}\n', encoding="utf-8")
    record, data = w8.inspect_json_artifact(json_path, tmp_path)
    assert record["status"] == "READABLE"
    assert record["sha256"] == w8.sha256_file(json_path)
    assert data == {"value": 3}

    bad_path = tmp_path / "bad.json"
    bad_path.write_text("not-json", encoding="utf-8")
    bad_record, bad_data = w8.inspect_json_artifact(bad_path, tmp_path)
    assert bad_record["status"] == "UNREADABLE"
    assert bad_data is None

    ply_path = tmp_path / "point_cloud.ply"
    ply_path.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 2\nend_header\npayload")
    ply = w8.inspect_ply_artifact(ply_path, tmp_path)
    assert ply["status"] == "READABLE"
    assert ply["vertex_count"] == 2


def test_identical_numerical_summaries_are_byte_stable():
    first = {"z": [1.0, 2.0], "a": {"value": 3, "status": "PASS"}}
    second = {"a": {"status": "PASS", "value": 3}, "z": [1.0, 2.0]}
    assert w8.stable_json_bytes(first) == w8.stable_json_bytes(second)
    assert w8.stable_json_bytes(first).endswith(b"\n")
    with pytest.raises(ValueError):
        w8.stable_json_bytes({"bad": float("nan")})


def test_legacy_fail_phase_contradiction_is_flagged():
    legacy = {
        "overall_verdict": "FAIL_PHASE",
        "verdict_explanation": "22 deg exceeds 45 deg",
        "multi_camera_summary": {
            "mean_phase_err_deg": 22.0,
            "passing_cameras_count": 2,
        },
        "cameras": {},
    }
    result = w8._legacy_optical_reconciliation(legacy)
    assert result["status"] == "INCONSISTENT"
    assert result["stored_verdict_is_not_w8_physical_verdict"] is True
    assert "contradicts" in result["inconsistencies"][0]


@pytest.mark.parametrize("legacy_definition", ["normalized_sequence_cycles", "export_duration_physical_hz"])
def test_stored_trajectory_timebase_is_identified_by_exact_reproduction(tmp_path: Path, legacy_definition: str):
    capture_n_frames = 20
    capture_fps = 20.0
    f0_hz = 1.5
    raw_times = np.linspace(0.0, 1.0, 16, endpoint=False, dtype=np.float32)
    physical_times = raw_times * (capture_n_frames / capture_fps)
    trajectories = np.zeros((4, 16, 3), dtype=np.float32)
    trajectories[:, :, 0] = 0.03 * np.cos(2 * np.pi * f0_hz * physical_times)[None, :]
    canonical = np.zeros((4, 3), dtype=np.float32)
    opacity = np.full(4, 0.5, dtype=np.float32)
    path = tmp_path / "trajectories.npz"
    np.savez(path, traj=trajectories, canonical_xyz=canonical, opacity=opacity, times=raw_times)

    if legacy_definition == "normalized_sequence_cycles":
        legacy_times = raw_times
    else:
        legacy_times = raw_times * (trajectories.shape[1] / capture_fps)
    legacy_summary = w8._summary(w8._legacy_harmonic_amplitudes(trajectories, legacy_times, f0_hz))
    legacy = {
        "trajectory_3d": {
            "p50_amp": legacy_summary["p50"],
            "p90_amp": legacy_summary["p90"],
            "p99_amp": legacy_summary["p99"],
            "max_amp": legacy_summary["max"],
        }
    }
    artifact, evaluation = w8.evaluate_trajectory_artifact(
        path,
        repo_root=tmp_path,
        legacy=legacy,
        capture_n_frames=capture_n_frames,
        capture_fps=capture_fps,
        f0_hz=f0_hz,
    )
    reconciliation = evaluation["legacy_reconciliation"]
    assert artifact["status"] == "READABLE"
    assert reconciliation["stored_metric_identification_status"] == "REPRODUCED"
    assert reconciliation["legacy_definition"] == legacy_definition
    assert max(reconciliation["absolute_deltas"].values()) <= 1e-7
    assert set(reconciliation["candidate_definitions"]) == {
        "normalized_sequence_cycles",
        "export_duration_physical_hz",
    }
