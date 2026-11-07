"""core/scene/imposed_motion.py

Deterministic imposed-motion fixtures for W10 (S0). They bypass motion
discovery: a known f0 sinusoid (or small-angle rigid rotation) is imposed
through the SAME shared deformation dispatch used by training, offline
rendering, trajectory extraction, and amplification, so implementation
attenuation, timestamp errors, branch coupling, and export mismatch can be
measured without any optimization.

Every fixture returns an ImposedScene (a minimal GaussianModel stand-in) plus a
declaration of the exact imposed signal. Recovery is measured by fitting the
known phasor at f0 on trajectories sampled through
scene.deformation_dispatch.dispatch_deformation — the same code path the
rasterizer entry points call.

CPU-only: torch + numpy, no CUDA, no rasterizer. Also importable in the
orchestrator sandbox tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from scene.motion_components import FourierComponentTrajectory, MotionComponents


F0_HZ = 5.690745121784875
FPS = 20.004025315610498
N_FRAMES = 261
DURATION_S = N_FRAMES / FPS  # 13.047374 s, first-to-last span is (N-1)/fps


@dataclass
class ImposedSignal:
    """Exact analytic signal a fixture imposes on its moving subset."""

    kind: str  # "translation" | "rotation"
    frequency_hz: float
    amplitude_m: float = 0.0  # translation amplitude (peak)
    amplitude_rad: float = 0.0  # rotation angle amplitude (peak)
    axis: tuple = (1.0, 0.0, 0.0)
    phase_deg: float = 0.0
    indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def displacement_m(self, times_s: np.ndarray) -> np.ndarray:
        """Analytic translation displacement (T,3) at physical times."""
        t = np.asarray(times_s, dtype=np.float64).reshape(-1)
        w = 2.0 * np.pi * self.frequency_hz
        phase = math.radians(self.phase_deg)
        mag = self.amplitude_m * np.sin(w * t + phase)
        axis = np.asarray(self.axis, dtype=np.float64)
        axis = axis / np.linalg.norm(axis)
        return mag[:, None] * axis[None, :]

    def angle_rad(self, times_s: np.ndarray) -> np.ndarray:
        t = np.asarray(times_s, dtype=np.float64).reshape(-1)
        w = 2.0 * np.pi * self.frequency_hz
        phase = math.radians(self.phase_deg)
        return self.amplitude_rad * np.sin(w * t + phase)


class ImposedScene:
    """Minimal GaussianModel stand-in accepted by dispatch_deformation."""

    def __init__(
        self,
        xyz: torch.Tensor,
        *,
        residual_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        motion_components: Optional[MotionComponents] = None,
        component_logits: Optional[torch.Tensor] = None,
    ):
        self.get_xyz = xyz
        self._scaling = torch.full((xyz.shape[0], 3), -4.0)  # small activated scales
        self._rotation = torch.zeros((xyz.shape[0], 4))
        self._rotation[:, 0] = 1.0
        self._opacity = torch.full((xyz.shape[0], 1), 2.0)  # activated opacity ~0.88
        self.get_features = torch.zeros((xyz.shape[0], 3, 3))
        self.motion_components = motion_components
        if component_logits is not None:
            self._motion_component_logits = component_logits
        self._residual_fn = residual_fn

    def _deformation(self, means3D, scales, rotations, opacity, shs, time):
        """Analytic HexPlane-residual stand-in: returns the fine-stage tuple."""
        if self._residual_fn is None:
            return means3D, scales, rotations, opacity, shs
        displacement = self._residual_fn(means3D, time)  # [N, 3]
        return means3D + displacement, scales, rotations, opacity, shs


def _sinusoid_residual(indices: np.ndarray, signal: ImposedSignal):
    """Build a residual_fn imposing `signal` on `indices` (others zero)."""

    def residual_fn(means3D: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        t = time[:, 0].detach().cpu().numpy().astype(np.float64)
        # one shared timestamp per dispatch call; normalized -> physical
        t0 = float(t.reshape(-1)[0]) * DURATION_S
        disp = np.zeros((means3D.shape[0], 3), dtype=np.float64)
        imposed = signal.displacement_m(np.asarray([t0]))  # (1, 3)
        disp[indices] = imposed
        return torch.from_numpy(disp).to(dtype=means3D.dtype, device=means3D.device)

    return residual_fn


def _fourier_for_signal(signal: ImposedSignal) -> FourierComponentTrajectory:
    """Build a FourierComponentTrajectory reproducing `signal` exactly."""
    axis = np.asarray(signal.axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    phase = math.radians(signal.phase_deg)
    amp = signal.amplitude_m if signal.kind == "translation" else 0.0
    rot = signal.amplitude_rad if signal.kind == "rotation" else 0.0
    comp = FourierComponentTrajectory(
        base_frequency_hz=signal.frequency_hz,
        fps=FPS,
        image_length=N_FRAMES,
        duration_s=DURATION_S,
        num_harmonics=1,
        learn_frequency=False,
        init_amplitude_m=amp if amp > 0 else 0.001,
        init_dominant_axis=list(axis) if signal.kind == "translation" else None,
        init_rotation_axis=list(axis) if signal.kind == "rotation" else None,
        max_amplitude_m=None,  # no tanh bounding: fixtures must be exact
    )
    with torch.no_grad():
        # a*cos(wt) + b*sin(wt) = A*sin(wt + phase) = A*sin(phase)cos(wt) + A*cos(phase)sin(wt)
        comp.a_trans.copy_(torch.tensor(amp * math.sin(phase), dtype=comp.a_trans.dtype))
        comp.b_trans.copy_(torch.tensor(amp * math.cos(phase), dtype=comp.b_trans.dtype))
        comp.a_rot.copy_(torch.tensor(rot * math.sin(phase), dtype=comp.a_rot.dtype))
        comp.b_rot.copy_(torch.tensor(rot * math.cos(phase), dtype=comp.b_rot.dtype))
    return comp


def _logits(n: int, q: float, indices: np.ndarray) -> torch.Tensor:
    """Two-logit softmax giving responsibility q on `indices`, ~0 elsewhere."""
    # softmax with null logit z0 = 0: q = e^z / (1 + e^z) => z = log(q / (1 - q))
    q = min(max(q, 1e-4), 1.0 - 1e-4)
    z = math.log(q / (1.0 - q))
    logits = torch.full((n, 1), -12.0)
    logits[indices, 0] = z
    return logits


def make_component_translation_fixture(
    *,
    amplitude_m: float = 2e-3,
    axis: Sequence[float] = (0.0, 1.0, 0.0),
    phase_deg: float = 0.0,
    n_points: int = 64,
    responsibility: float = 1.0,
    f0_hz: float = F0_HZ,
) -> tuple:
    """Fixture 1: component-only sinusoidal translation (fixture 2 is residual)."""
    xyz = torch.randn(n_points, 3) * 0.5
    idx = np.arange(n_points)
    signal = ImposedSignal(
        kind="translation",
        frequency_hz=f0_hz,
        amplitude_m=amplitude_m,
        axis=tuple(axis),
        phase_deg=phase_deg,
        indices=idx,
    )
    comp = MotionComponents(num_components=1, components=[_fourier_for_signal(signal)], is_active=True)
    scene = ImposedScene(xyz, motion_components=comp, component_logits=_logits(n_points, responsibility, idx))
    return scene, signal


def make_residual_translation_fixture(
    *,
    amplitude_m: float = 2e-3,
    axis: Sequence[float] = (0.0, 1.0, 0.0),
    phase_deg: float = 0.0,
    n_points: int = 64,
    moving_fraction: float = 0.5,
    f0_hz: float = F0_HZ,
) -> tuple:
    """Fixture 2: residual-only (HexPlane-path) sinusoidal translation."""
    xyz = torch.randn(n_points, 3) * 0.5
    n_move = max(1, int(n_points * moving_fraction))
    idx = np.arange(n_move)
    signal = ImposedSignal(
        kind="translation",
        frequency_hz=f0_hz,
        amplitude_m=amplitude_m,
        axis=tuple(axis),
        phase_deg=phase_deg,
        indices=idx,
    )
    scene = ImposedScene(xyz, residual_fn=_sinusoid_residual(idx, signal))
    return scene, signal


def make_combined_fixture(
    *,
    residual_amplitude_m: float = 1.5e-3,
    component_amplitude_m: float = 1.0e-3,
    relation: str = "sum",  # "sum" | "cancel" | "quadrature"
    axis: Sequence[float] = (0.0, 1.0, 0.0),
    n_points: int = 64,
    f0_hz: float = F0_HZ,
) -> tuple:
    """Fixture 3: combined component + residual with known sums/cancellation/phase."""
    xyz = torch.randn(n_points, 3) * 0.5
    idx = np.arange(n_points)
    axis_t = tuple(axis)
    if relation == "sum":
        res_sig = ImposedSignal("translation", f0_hz, residual_amplitude_m, 0.0, axis_t, 0.0, idx)
        comp_sig = ImposedSignal("translation", f0_hz, component_amplitude_m, 0.0, axis_t, 0.0, idx)
    elif relation == "cancel":
        res_sig = ImposedSignal("translation", f0_hz, residual_amplitude_m, 0.0, axis_t, 0.0, idx)
        comp_sig = ImposedSignal("translation", f0_hz, residual_amplitude_m, 0.0, axis_t, 180.0, idx)
        component_amplitude_m = residual_amplitude_m
    elif relation == "quadrature":
        res_sig = ImposedSignal("translation", f0_hz, residual_amplitude_m, 0.0, axis_t, 0.0, idx)
        comp_sig = ImposedSignal("translation", f0_hz, component_amplitude_m, 0.0, axis_t, 90.0, idx)
    else:
        raise ValueError(f"Unknown relation: {relation!r}")
    comp = MotionComponents(num_components=1, components=[_fourier_for_signal(comp_sig)], is_active=True)
    scene = ImposedScene(
        xyz,
        residual_fn=_sinusoid_residual(idx, res_sig),
        motion_components=comp,
        component_logits=_logits(n_points, 1.0, idx),
    )
    return scene, (res_sig, comp_sig)


def make_rigid_rotation_fixture(
    *,
    amplitude_rad: float = 0.02,
    axis: Sequence[float] = (0.0, 0.0, 1.0),
    pivot: Sequence[float] = (0.1, -0.2, 0.3),
    phase_deg: float = 0.0,
    n_points: int = 64,
    f0_hz: float = F0_HZ,
) -> tuple:
    """Fixture 4: small-angle rigid rotation with known center and axis."""
    xyz = torch.randn(n_points, 3) * 0.5
    idx = np.arange(n_points)
    signal = ImposedSignal(
        kind="rotation",
        frequency_hz=f0_hz,
        amplitude_rad=amplitude_rad,
        axis=tuple(axis),
        phase_deg=phase_deg,
        indices=idx,
    )
    comp = _fourier_for_signal(signal)
    with torch.no_grad():
        comp.pivot.copy_(torch.tensor(pivot, dtype=comp.pivot.dtype).view(1, 3))
    mc = MotionComponents(num_components=1, components=[comp], is_active=True)
    scene = ImposedScene(xyz, motion_components=mc, component_logits=_logits(n_points, 1.0, idx))
    return scene, signal


def make_static_control_fixture(*, n_points: int = 64) -> tuple:
    """Fixture 5: null-assigned controls that must not acquire component motion."""
    xyz = torch.randn(n_points, 3) * 0.5
    idx = np.arange(n_points)  # none move
    signal = ImposedSignal("translation", F0_HZ, 0.0, 0.0, (1.0, 0.0, 0.0), 0.0, idx)
    comp = MotionComponents(num_components=1, components=[_fourier_for_signal(signal)], is_active=True)
    scene = ImposedScene(xyz, motion_components=comp, component_logits=_logits(n_points, 0.0, idx))
    return scene, signal


def camera_like_times(
    *,
    n_cameras: int = 10,
    n_frames: int = N_FRAMES,
    offsets_s: Optional[Sequence[float]] = None,
    fps: float = FPS,
) -> np.ndarray:
    """Nonuniform per-camera physical timestamps (offset-shifted capture grid)."""
    base = np.arange(n_frames) / fps
    if offsets_s is None:
        rng = np.linspace(0.0, 0.5 / fps, n_cameras)  # <= half-frame stagger
        offsets_s = rng.tolist()
    times = np.concatenate([base + float(off) for off in offsets_s[:n_cameras]])
    return np.sort(times)


def off_grid_times(times_s: np.ndarray, n_extra: int = 37) -> np.ndarray:
    """Append deterministic off-grid times strictly between camera samples."""
    rng = np.random.default_rng(10)
    lo = float(times_s.min())
    hi = float(times_s.max())
    extra = rng.uniform(lo, hi, size=n_extra)
    return np.unique(np.concatenate([times_s, extra]))


def sample_branch_trajectory(
    scene: ImposedScene,
    times_phys_s: np.ndarray,
    *,
    branch: str,
    component_gain: float = 1.0,
    stage: str = "fine",
) -> np.ndarray:
    """Sample one branch through the shared dispatch (extraction consumer path).

    Returns (T, N, 3) positions in scene units (meters).
    """
    from scene.deformation_dispatch import dispatch_deformation

    t = np.asarray(times_phys_s, dtype=np.float64).reshape(-1)
    t_norm = t / DURATION_S
    n = scene.get_xyz.shape[0]
    traj = np.empty((t.size, n, 3), dtype=np.float64)
    with torch.no_grad():
        for i, value in enumerate(t_norm):
            time = torch.full((n, 1), float(value), dtype=torch.float32)
            means, _, _, _, _ = dispatch_deformation(
                pc=scene,
                means3D=scene.get_xyz,
                scales=scene._scaling,
                rotations=scene._rotation,
                opacity=scene._opacity,
                shs=scene.get_features,
                time=time,
                stage=stage,
                motion_branch=branch,
                component_gain=component_gain,
            )
            traj[i] = means.numpy()
    return traj


def fit_phasor_3d(
    trajectory: np.ndarray, times_s: np.ndarray, f0_hz: float
) -> dict:
    """Per-point 3D phasor fit at f0 on a (T,N,3) trajectory (W8 definitions)."""
    traj = np.asarray(trajectory, dtype=np.float64)
    t = np.asarray(times_s, dtype=np.float64).reshape(-1)
    n = traj.shape[1]
    design = np.column_stack((np.ones_like(t), np.cos(2 * np.pi * f0_hz * t), np.sin(2 * np.pi * f0_hz * t)))
    pinv = np.linalg.pinv(design)
    # coeff[n, a, b]: design coefficient a (const/cos/sin) for point n, axis b
    coeff = np.einsum("tnb,at->nab", traj, pinv)
    cos_c = coeff[:, 1, :]
    sin_c = coeff[:, 2, :]
    amp = np.hypot(cos_c, sin_c)  # (n, 3) per-axis amplitude
    amp_3d = np.linalg.norm(amp, axis=1)  # (n,)
    recon = np.einsum("ta,nab->tnb", design, coeff)
    resid = traj - recon
    total_power = ((traj - traj.mean(axis=0, keepdims=True)) ** 2).mean(axis=(0, 2))
    resid_power = (resid**2).mean(axis=(0, 2))
    return {
        "amplitude_per_axis_m": amp,
        "amplitude_3d_m": amp_3d,
        "cos_coeff": cos_c,
        "sin_coeff": sin_c,
        "off_target_residual_power_m2": resid_power,
        "total_power_m2": total_power,
        "off_target_fraction": np.divide(resid_power, total_power, out=np.zeros_like(resid_power), where=total_power > 1e-20),
    }
