"""W10 (S0) imposed-motion forward characterization and gain-invariance tests.

All tests run the SAME shared deformation dispatch used by training, offline
rendering, trajectory extraction, and amplification (CPU torch, no CUDA).
Preregistered imposed-fundamental gates (W10 §3): amplitude gain 0.95-1.05,
absolute phase error < 2 degrees, no material off-target component.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CORE_DIR = REPO_ROOT / "core"
for directory in (REPO_ROOT, CORE_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

if "simple_knn" not in sys.modules:
    import types

    knn = types.ModuleType("simple_knn")
    knn_c = types.ModuleType("simple_knn._C")
    knn_c.distCUDA2 = lambda *args, **kwargs: None
    knn._C = knn_c
    sys.modules["simple_knn"] = knn
    sys.modules["simple_knn._C"] = knn_c

from scene import imposed_motion as im
from scene.deformation_dispatch import dispatch_deformation


AMP_GATE = (0.95, 1.05)
PHASE_GATE_DEG = 2.0
OFFTARGET_GATE = 0.01  # off-target fraction of total temporal power


def _phasor_metrics(traj, times, signal, indices):
    fit = im.fit_phasor_3d(traj, times, signal.frequency_hz)
    amp = fit["amplitude_3d_m"][indices]
    axis = np.asarray(signal.axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    # signed projection on the imposed axis for phase comparison
    cos_p = fit["cos_coeff"][indices] @ axis
    sin_p = fit["sin_coeff"][indices] @ axis
    # imposed reference: a= A sin(phase), b= A cos(phase) (z = a - i b convention)
    ref_cos = signal.amplitude_m * np.sin(np.radians(signal.phase_deg))
    ref_sin = signal.amplitude_m * np.cos(np.radians(signal.phase_deg))
    cross = cos_p * ref_sin - sin_p * ref_cos
    dot = cos_p * ref_cos + sin_p * ref_sin
    phase_err = np.abs(np.degrees(np.arctan2(cross, dot)))
    amp_ratio = amp / max(signal.amplitude_m, 1e-12)
    return amp_ratio, phase_err, fit["off_target_fraction"][indices]


def test_component_translation_forward_response():
    scene, signal = im.make_component_translation_fixture(amplitude_m=2e-3, phase_deg=30.0)
    times = im.off_grid_times(im.camera_like_times())
    traj = im.sample_branch_trajectory(scene, times, branch="component_only")
    amp_ratio, phase_err, off = _phasor_metrics(traj, times, signal, signal.indices)
    assert amp_ratio.mean() == pytest.approx(1.0, abs=AMP_GATE[1] - 1.0)
    assert amp_ratio.min() >= AMP_GATE[0] and amp_ratio.max() <= AMP_GATE[1]
    assert phase_err.max() < PHASE_GATE_DEG
    assert off.max() < OFFTARGET_GATE
    # combined == component-only when no residual; canonical is static
    traj_combined = im.sample_branch_trajectory(scene, times, branch="combined")
    traj_canon = im.sample_branch_trajectory(scene, times, branch="canonical")
    assert np.allclose(traj_combined, traj, atol=1e-7)
    assert np.allclose(traj_canon, traj_canon[0:1], atol=1e-9)


def test_residual_translation_forward_response():
    scene, signal = im.make_residual_translation_fixture(amplitude_m=1.5e-3, phase_deg=-45.0)
    times = im.off_grid_times(im.camera_like_times())
    traj = im.sample_branch_trajectory(scene, times, branch="hexplane_only")
    amp_ratio, phase_err, off = _phasor_metrics(traj, times, signal, signal.indices)
    assert amp_ratio.min() >= AMP_GATE[0] and amp_ratio.max() <= AMP_GATE[1]
    assert phase_err.max() < PHASE_GATE_DEG
    assert off.max() < OFFTARGET_GATE
    # control (non-moving) subset stays static
    static_idx = np.setdiff1d(np.arange(traj.shape[1]), signal.indices)
    static_spread = np.linalg.norm(
        traj[:, static_idx, :] - traj[:, static_idx, :].mean(axis=0), axis=2
    ).max()
    assert static_spread < 1e-9
    # component branch contributes nothing (no components configured): equals canonical
    traj_comp = im.sample_branch_trajectory(scene, times, branch="component_only")
    canon = np.broadcast_to(scene.get_xyz.numpy()[None, :, :], traj_comp.shape)
    assert np.allclose(traj_comp, canon, atol=1e-9)


@pytest.mark.parametrize("relation", ["sum", "cancel", "quadrature"])
def test_combined_branch_sum_cancel_quadrature(relation):
    scene, (res_sig, comp_sig) = im.make_combined_fixture(
        residual_amplitude_m=1.5e-3, component_amplitude_m=1.0e-3, relation=relation
    )
    times = im.off_grid_times(im.camera_like_times())
    traj_hex = im.sample_branch_trajectory(scene, times, branch="hexplane_only")
    traj_comp = im.sample_branch_trajectory(scene, times, branch="component_only")
    traj_comb = im.sample_branch_trajectory(scene, times, branch="combined")
    # branch composition identity: combined = hexplane + (component - canonical)
    identity = traj_hex + (traj_comp - scene.get_xyz.numpy()[None, :, :])
    assert np.allclose(traj_comb, identity, atol=1e-7)
    # verify the imposed total per relation
    expected = res_sig.displacement_m(times) + comp_sig.displacement_m(times)
    recovered = traj_comb - scene.get_xyz.numpy()[None, :, :]
    err = np.linalg.norm(recovered - expected[:, None, :], axis=2).max()
    assert err < 1e-6
    if relation == "cancel":
        total_amp = np.linalg.norm(expected, axis=1).max()
        assert total_amp < 1e-9
    if relation == "quadrature":
        total_amp = np.linalg.norm(expected, axis=1).max()
        assert total_amp == pytest.approx(
            np.hypot(1.5e-3, 1.0e-3), abs=1e-6
        )


def test_rigid_rotation_forward_response():
    pivot = (0.1, -0.2, 0.3)
    scene, signal = im.make_rigid_rotation_fixture(
        amplitude_rad=0.02, axis=(0.0, 0.0, 1.0), pivot=pivot
    )
    times = im.off_grid_times(im.camera_like_times())
    traj = im.sample_branch_trajectory(scene, times, branch="component_only")
    xyz = scene.get_xyz.numpy()
    expected = []
    omega = signal.axis / np.linalg.norm(signal.axis)
    for t in times:
        theta = float(signal.angle_rad(np.asarray([t]))[0])
        centered = xyz - np.asarray(pivot)
        # Rodrigues
        cross = np.cross(omega, centered)
        dot = (centered * omega).sum(axis=1, keepdims=True)
        rot = (
            centered * np.cos(theta)
            + cross * np.sin(theta)
            + omega * dot * (1.0 - np.cos(theta))
        )
        expected.append(rot + np.asarray(pivot))
    expected = np.stack(expected, axis=0)
    # float32 dispatch vs float64 reference: 1e-5 is float32-appropriate here
    assert np.allclose(traj, expected, atol=1e-5)


def test_static_control_has_no_motion():
    scene, _ = im.make_static_control_fixture()
    times = im.off_grid_times(im.camera_like_times())
    for branch in ("component_only", "hexplane_only", "combined"):
        traj = im.sample_branch_trajectory(scene, times, branch=branch)
        spread = np.linalg.norm(traj - traj[0:1], axis=2).max()
        assert spread < 1e-9


def test_gain_invariance_zero_one_gamma():
    scene, signal = im.make_combined_fixture(
        residual_amplitude_m=1.5e-3, component_amplitude_m=1.0e-3, relation="quadrature"
    )
    times = im.off_grid_times(im.camera_like_times())
    canon = scene.get_xyz.numpy()[None, :, :]

    g0 = im.sample_branch_trajectory(scene, times, branch="combined", component_gain=0.0)
    g1 = im.sample_branch_trajectory(scene, times, branch="combined", component_gain=1.0)
    gg = im.sample_branch_trajectory(scene, times, branch="combined", component_gain=2.5)

    # Gain 1 == default dispatch exactly (production path unchanged)
    g_default = im.sample_branch_trajectory(scene, times, branch="combined")
    assert np.array_equal(g1, g_default)
    # Gain 0 == hexplane-only exactly (component removed exactly)
    g_hex = im.sample_branch_trajectory(scene, times, branch="hexplane_only")
    assert np.array_equal(g0, g_hex)
    # Gain gamma: residual unchanged, component scaled by gamma
    comp_part = im.sample_branch_trajectory(scene, times, branch="component_only") - canon
    resid_part = g_hex - canon
    expected = canon + resid_part + 2.5 * comp_part
    assert np.allclose(gg, expected, atol=1e-7)
    # residual jitter under gain: unchanged
    assert np.allclose((g0 - canon), resid_part, atol=1e-12)
    # gain 0 with component-only branch == canonical
    c0 = im.sample_branch_trajectory(scene, times, branch="component_only", component_gain=0.0)
    assert np.allclose(c0, np.broadcast_to(canon, c0.shape), atol=1e-9)


def test_gain_exact_noop_default():
    """component_gain=1.0 must be bit-identical to the legacy call signature."""
    scene, _ = im.make_component_translation_fixture()
    time = torch.full((scene.get_xyz.shape[0], 1), 0.37)
    base = dispatch_deformation(
        pc=scene,
        means3D=scene.get_xyz,
        scales=scene._scaling,
        rotations=scene._rotation,
        opacity=scene._opacity,
        shs=scene.get_features,
        time=time,
        stage="fine",
    )
    gained = dispatch_deformation(
        pc=scene,
        means3D=scene.get_xyz,
        scales=scene._scaling,
        rotations=scene._rotation,
        opacity=scene._opacity,
        shs=scene.get_features,
        time=time,
        stage="fine",
        component_gain=1.0,
    )
    for a, b in zip(base, gained):
        assert torch.equal(a, b)


def test_offgrid_and_nonuniform_timestamp_recovery():
    """Camera-like nonuniform timestamps + off-grid times recover the phasor."""
    scene, signal = im.make_component_translation_fixture(amplitude_m=3e-3, phase_deg=120.0)
    cam_times = im.camera_like_times(n_cameras=10)
    times = im.off_grid_times(cam_times)
    traj = im.sample_branch_trajectory(scene, times, branch="component_only")
    amp_ratio, phase_err, off = _phasor_metrics(traj, times, signal, signal.indices)
    assert amp_ratio.min() >= AMP_GATE[0] and amp_ratio.max() <= AMP_GATE[1]
    assert phase_err.max() < PHASE_GATE_DEG
    assert off.max() < OFFTARGET_GATE
