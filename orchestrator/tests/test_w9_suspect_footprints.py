"""CPU regression tests for W9 suspect selection, metrics, and projection helpers."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import export_w9_suspect_footprints as w9s


def _sine_traj(n=4, t_count=16, amp_mm=(2.0, 0.0, 0.0), f0=5.690745121784875, fps=20.004025315610498):
    t = np.arange(t_count) / fps
    traj = np.zeros((n, t_count, 3))
    for axis in range(3):
        traj[:, :, axis] = (amp_mm[axis] / 1000.0) * np.sin(2 * np.pi * f0 * t)[None, :]
    return traj, t


def test_population_metrics_recovers_known_amplitude_and_phase():
    traj, t = _sine_traj(amp_mm=(2.0, 1.0, 0.0))
    canonical = np.zeros((traj.shape[0], 3))
    metrics = w9s.population_metrics(traj, canonical, t, f0_hz=5.690745121784875)
    amp = metrics["harmonic_amplitude_m"] * 1000.0
    # sqrt(2^2 + 1^2) mm fundamental; sampled-sine lstsq is near-exact
    assert amp == pytest.approx(np.sqrt(5.0), abs=1e-6)
    expected_excursion = float(
        np.linalg.norm(traj - traj.mean(axis=1, keepdims=True), axis=2).max()
    )
    assert metrics["maximum_excursion_m"][0] == pytest.approx(expected_excursion, abs=1e-12)
    expected_canonical = float(np.linalg.norm(traj - canonical[:, None, :], axis=2).max())
    assert metrics["canonical_max_displacement_m"][0] == pytest.approx(expected_canonical, abs=1e-12)
    # x-axis pure sine at t=0 rising -> cos coeff 0, sin coeff positive,
    # phasor phase -90 deg under the eval_w8_frozen z = c1 - i*c2 convention
    assert metrics["cos_coeff"][0, 0] == pytest.approx(0.0, abs=1e-9)
    assert metrics["sin_coeff"][0, 0] > 0
    assert w9s.phase_deg(metrics["cos_coeff"][0, 0], metrics["sin_coeff"][0, 0]) == pytest.approx(-90.0, abs=1e-6)


def test_population_metrics_rejects_mismatched_shapes():
    traj, t = _sine_traj()
    with pytest.raises(ValueError):
        w9s.population_metrics(traj, np.zeros((3, 3)), t, f0_hz=5.690745121784875)
    with pytest.raises(ValueError):
        w9s.population_metrics(traj, np.zeros((4, 3)), t[:-1], f0_hz=5.690745121784875)


def test_select_suspects_unions_top_sets_and_extra_ids():
    rng = np.random.default_rng(0)
    harmonic = rng.uniform(0.0, 1.0, size=1000)
    excursion = rng.uniform(0.0, 1.0, size=1000)
    suspects = w9s.select_suspects(harmonic, excursion, top_harmonic=10, top_excursion=10)
    assert suspects.size >= 10  # overlap possible
    assert set(np.argsort(harmonic)[-10:].tolist()) <= set(suspects.tolist())
    assert set(np.argsort(excursion)[-10:].tolist()) <= set(suspects.tolist())
    with_extra = w9s.select_suspects(
        harmonic, excursion, top_harmonic=0, top_excursion=0, extra_indices=[7, 42]
    )
    assert with_extra.tolist() == [7, 42]
    with pytest.raises(ValueError):
        w9s.select_suspects(harmonic, excursion, extra_indices=[1000])


def test_visibility_from_projections_summarizes_flags():
    from scripts import export_w9_canonical_visibility as w9v

    flags = np.array(
        [
            [True, False, True],
            [False, False, True],
        ]
    )
    summary = w9v.visibility_from_projections(flags)
    assert summary["in_any_camera"].tolist() == [True, False, True]
    assert summary["camera_count"].tolist() == [1, 0, 2]
    assert summary["per_camera_visible_points"].tolist() == [2, 1]
    assert summary["population"] == 3 and summary["n_cameras"] == 2
    with pytest.raises(ValueError):
        w9v.visibility_from_projections(flags.reshape(-1))


def test_phase_deg_matches_phasor_convention():
    # Pure cosine: z = c1 -> phase 0; pure sine: z = -i*c2 -> phase -90
    assert w9s.phase_deg(1.0, 0.0) == pytest.approx(0.0)
    assert w9s.phase_deg(0.0, 1.0) == pytest.approx(-90.0)


def test_approximate_footprint_radius_scales_with_scale_and_depth():
    scale = np.array([[0.01, 0.005, 0.002]])
    depth = np.array([2.0])
    radius = w9s.approximate_footprint_radius_px(scale, depth, focal_px=1000.0)
    assert radius[0] == pytest.approx(1000.0 * 0.01 / 2.0)


def test_project_points_matches_expected_pixel():
    """A synthetic OpenGL-style camera at the origin looking down -Z."""

    import torch

    width, height = 200, 100
    fovx = np.radians(90.0)  # focal_px = width / (2*tan45) = 100
    proj = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],  # placeholder z row; unused by ndc mapping
            [0.0, 0.0, -1.0, 0.0],
        ]
    )
    world_view = np.eye(4)
    points = np.array(
        [
            [0.0, 0.0, -2.0],  # center -> pixel (100, 50)
            [2.0, 0.0, -2.0],  # ndc_x=1 -> u=200 (edge)
            [0.0, 0.0, 2.0],  # behind camera -> not in frame
        ]
    )
    result = w9s.project_points(
        points,
        torch.from_numpy(world_view),
        torch.from_numpy(proj),
        width=width,
        height=height,
        fovx_rad=fovx,
    )
    assert result["u_px"][0] == pytest.approx(100.0, abs=1e-6)
    assert result["v_px"][0] == pytest.approx(50.0, abs=1e-6)
    assert result["ndc_x"][1] == pytest.approx(1.0, abs=1e-6)
    assert result["in_frame"].tolist() == [True, True, False]
    assert result["depth_m"][0] == pytest.approx(2.0, abs=1e-6)
    assert result["focal_px"] == pytest.approx(100.0, abs=1e-6)
