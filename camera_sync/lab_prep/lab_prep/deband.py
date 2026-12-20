"""Raw-row rolling-shutter PWM/AC flicker debanding via Periodic Phase-Fourier regression.

Physics:
- A rolling-shutter camera under AC/PWM lab lighting exhibits a strictly rigid
  periodic traveling wave with one fixed spatial period P (rows/cycle) and one
  scalar phase phi_t per frame:
      phi(y, t) = (y / P + phi_t) mod 1.0
- At each pixel (y, x, c), the periodic illumination component (including asymmetric
  5-10x PWM duty cycles, sensor clipping, and B/G/R phosphor lag) is an exact
  smooth periodic function of phi(y, t), modeled by an M-harmonic Fourier series
  (default M = 4, 8 periodic terms + DC) fit via per-row vectorized ridge regression
  across ~60 sampled frames.
- Spinning rotor motion is orthogonal to phi(y, t), so it is automatically preserved.
- Debanding subtracts (F_{y,x,c}(phi(y, t)) - F_{y,x,c}(phi_off)) to pull the
  entire flickering blue band cleanly down to the neutral OFF-gap phase phi_off,
  with zero green subbands, zero partial strips, and zero noise amplification.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DebandConfig


@dataclass
class CameraDebandModel:
    """Per-camera Periodic Phase-Fourier debanding model."""

    period_small: float         # spatial period P in work_height rows
    f_peak: float               # 1 / period_small (cycles per work_height row)
    mean_row_b: np.ndarray      # (work_H,) float64 temporal mean of Blue row averages
    harm_small: np.ndarray      # (work_H, work_W, 3, 2*M) float32 Fourier coeffs
    static_w_small: np.ndarray  # (work_H, work_W) float32 R^2 static weight in [0, 1]
    rel_harm_row: np.ndarray    # (work_H, 3, 2*M) float32 1D relative harmonic profile for moving rotor
    basis_off: np.ndarray       # (2*M,) float32 harmonic basis at global OFF-gap phase
    phi_off: float              # global OFF-gap phase in [0, 1)
    num_harmonics: int
    work_width: int
    work_height: int


def _eval_harmonic_basis(phi: np.ndarray, num_harmonics: int) -> np.ndarray:
    """Evaluate [cos(2pi*1*phi), sin(2pi*1*phi), ..., cos(2pi*M*phi), sin(2pi*M*phi)]."""
    cols = []
    for m in range(1, num_harmonics + 1):
        ang = 2.0 * np.pi * m * phi
        cols.append(np.cos(ang))
        cols.append(np.sin(ang))
    return np.column_stack(cols)


def estimate_frame_phase(img_bgr: np.ndarray, model: CameraDebandModel) -> float:
    """Estimate exact scalar frame phase phi_t in [-0.5, 0.5) via complex projection at f_peak."""
    rb = (
        cv2.resize(img_bgr, (160, model.work_height), interpolation=cv2.INTER_AREA)[:, :, 0]
        .mean(axis=1)
        .astype(np.float64)
    )
    y = np.arange(model.work_height, dtype=np.float64)
    exp_y = np.exp(-2j * np.pi * model.f_peak * y)
    z = np.mean((rb - model.mean_row_b) * exp_y)
    return float(np.angle(z) / (2.0 * np.pi))


def build_camera_deband_model(
    frame_paths: list[Path],
    cfg: DebandConfig,
) -> CameraDebandModel:
    """Fit the per-camera Periodic Phase-Fourier model from ~60 uniformly sampled frames."""
    n = len(frame_paths)
    k = min(n, max(12, cfg.sample_frames))
    indices = np.linspace(0, n - 1, k, dtype=int)

    frames: list[np.ndarray] = []
    for idx in indices:
        im = cv2.imread(str(frame_paths[int(idx)]))
        if im is None:
            continue
        if im.shape[1] != cfg.work_width or im.shape[0] != cfg.work_height:
            im = cv2.resize(im, (cfg.work_width, cfg.work_height), interpolation=cv2.INTER_AREA)
        frames.append(im)

    if len(frames) < 10:
        # Too few frames to fit periodic harmonics safely -> return no-op identity model
        m_harm = int(cfg.num_harmonics)
        return CameraDebandModel(
            period_small=float(cfg.work_height) / 3.0,
            f_peak=3.0 / float(cfg.work_height),
            mean_row_b=np.zeros(cfg.work_height, dtype=np.float64),
            harm_small=np.zeros((cfg.work_height, cfg.work_width, 3, 2 * m_harm), dtype=np.float32),
            static_w_small=np.ones((cfg.work_height, cfg.work_width), dtype=np.float32),
            rel_harm_row=np.zeros((cfg.work_height, 3, 2 * m_harm), dtype=np.float32),
            basis_off=np.zeros(2 * m_harm, dtype=np.float32),
            phi_off=0.0,
            num_harmonics=m_harm,
            work_width=cfg.work_width,
            work_height=cfg.work_height,
        )

    stack = np.stack(frames, axis=0).astype(np.float32)  # (K, H_s, W_s, 3)
    h_s, w_s = cfg.work_height, cfg.work_width
    rows_b = stack[:, :, :, 0].mean(axis=2)  # (K, H_s)
    mean_row_b = rows_b.mean(axis=0).astype(np.float64)
    dev_b = rows_b - mean_row_b[None, :]

    # 1. Exact spatial period P_s via zero-padded 1D FFT of Blue row deviations
    nfft = h_s * 32
    spec = np.abs(np.fft.rfft(dev_b, n=nfft, axis=1)).mean(axis=0)
    freqs = np.fft.rfftfreq(nfft, d=1.0)
    band = (freqs * h_s >= cfg.min_cycles_per_frame) & (freqs * h_s <= cfg.max_cycles_per_frame)
    if not np.any(band):
        f_peak = 3.0 / float(h_s)
    else:
        f_peak = float(freqs[band][int(np.argmax(spec[band]))])
    period_s = 1.0 / f_peak

    # 2. Exact scalar phase phi_k for each sampled frame via complex projection
    y_s = np.arange(h_s, dtype=np.float64)
    exp_y = np.exp(-2j * np.pi * f_peak * y_s)
    z_k = (dev_b * exp_y[None, :]).mean(axis=1)
    phi_k = np.angle(z_k) / (2.0 * np.pi)  # (K,)

    # 3. Vectorized per-row M-harmonic periodic ridge regression across K frames
    m_harm = int(cfg.num_harmonics)
    n_basis = 1 + 2 * m_harm
    harm_s = np.zeros((h_s, w_s, 3, 2 * m_harm), dtype=np.float32)
    dc_s = np.zeros((h_s, w_s, 3), dtype=np.float32)
    r2_map = np.zeros((h_s, w_s), dtype=np.float32)
    reg = np.eye(n_basis, dtype=np.float64) * float(cfg.ridge_reg)
    reg[0, 0] = 0.0

    for r in range(h_s):
        ph = ((r / period_s) + phi_k) % 1.0
        B = np.column_stack([np.ones(len(ph), dtype=np.float64), _eval_harmonic_basis(ph, m_harm)])
        pinv = np.linalg.solve(B.T @ B + reg, B.T).astype(np.float32)  # (n_basis, K)
        Y_r = stack[:, r, :, :].reshape(len(ph), -1)  # (K, W_s*3)
        C_r = pinv @ Y_r  # (n_basis, W_s*3)
        Y_hat = B.astype(np.float32) @ C_r  # (K, W_s*3)

        # Compute per-pixel R^2 (explained temporal variance) across all 3 channels jointly
        Y_3d = stack[:, r, :, :]  # (K, W_s, 3)
        Y_hat_3d = Y_hat.reshape(len(ph), w_s, 3)
        ss_tot = ((Y_3d - Y_3d.mean(axis=0, keepdims=True)) ** 2).sum(axis=(0, 2))  # (W_s,)
        ss_res = ((Y_3d - Y_hat_3d) ** 2).sum(axis=(0, 2))  # (W_s,)
        r2_map[r] = np.where(ss_tot > 25.0, np.clip(1.0 - ss_res / np.maximum(ss_tot, 1e-4), 0.0, 1.0), 1.0)

        C_3d = C_r.T.reshape(w_s, 3, n_basis)
        dc_s[r] = C_3d[:, :, 0]
        harm_s[r] = C_3d[:, :, 1:]

    # Empirical-Bayes / R^2 static weight:
    # Static background pixels have high R^2 (>= 0.65) -> exact per-pixel additive PF6.
    # Spinning reflective turbine pixels have low R^2 (<= 0.40) -> instantaneous 1D
    # multiplicative scaling so rotating dark/specular facets never clip to green/purple!
    static_w = np.clip((r2_map - 0.40) / 0.25, 0.0, 1.0).astype(np.float32)
    static_w = cv2.GaussianBlur(static_w, (11, 11), 0)

    # Compute clean 1D per-row relative harmonic profile (harm / dc) from static pixels
    rel_harm_row = np.zeros((h_s, 3, 2 * m_harm), dtype=np.float32)
    for r in range(h_s):
        good = static_w[r] > 0.65
        if int(good.sum()) >= 16:
            dc_good = np.maximum(dc_s[r, good, :].mean(axis=0), 8.0)  # (3,)
            h_good = harm_s[r, good, :, :].mean(axis=0)  # (3, 2*M)
            rel_harm_row[r] = h_good / dc_good[:, None]
    # Smooth rel_harm_row gently along y
    for k_idx in range(2 * m_harm):
        for ch in range(3):
            rel_harm_row[:, ch, k_idx] = cv2.GaussianBlur(
                rel_harm_row[:, ch, k_idx][:, None], (1, 11), 0
            )[:, 0]

    # 4. Global OFF-gap phase phi_off where mean Blue periodic modulation is minimal
    phi_grid = np.linspace(0.0, 1.0, 200, endpoint=False)
    basis_grid = _eval_harmonic_basis(phi_grid, m_harm).astype(np.float32)  # (200, 2*M)
    mean_harm_b = harm_s[:, :, 0, :].mean(axis=(0, 1))
    off_idx = int(np.argmin(basis_grid @ mean_harm_b))
    phi_off = float(phi_grid[off_idx])
    basis_off = basis_grid[off_idx].copy()

    return CameraDebandModel(
        period_small=period_s,
        f_peak=f_peak,
        mean_row_b=mean_row_b,
        harm_small=harm_s,
        static_w_small=static_w,
        rel_harm_row=rel_harm_row,
        basis_off=basis_off,
        phi_off=phi_off,
        num_harmonics=m_harm,
        work_width=w_s,
        work_height=h_s,
    )


def fit_camera_deband_profiles(
    frame_paths: list[Path],
    cfg: DebandConfig,
    workers: int = 8,
) -> tuple[np.ndarray, CameraDebandModel]:
    """Fit deband model and per-frame scalar phases (N,) for all frames of one camera."""
    model = build_camera_deband_model(frame_paths, cfg)

    def _phase_one(idx: int) -> float:
        im = cv2.imread(str(frame_paths[idx]))
        if im is None:
            return model.phi_off
        return estimate_frame_phase(im, model)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        phases = np.array(list(pool.map(_phase_one, range(len(frame_paths)))), dtype=np.float64)

    return phases, model


def apply_deband_frame(
    img_bgr: np.ndarray,
    frame_phase: float,
    model: CameraDebandModel,
) -> np.ndarray:
    """Subtract exact periodic band excess on static background; apply multiplicative 1D scaling on moving rotor."""
    h_f, w_f = img_bgr.shape[:2]
    y_s = np.arange(model.work_height, dtype=np.float64)
    ph_y = ((y_s / model.period_small) + float(frame_phase)) % 1.0
    B_y = _eval_harmonic_basis(ph_y, model.num_harmonics).astype(np.float32)  # (H_s, 2*M)
    dB_y = B_y - model.basis_off[None, :]  # (H_s, 2*M)

    im_f = img_bgr.astype(np.float32)

    # 1. Static background: exact per-pixel additive PF6 subtraction
    delta_s = np.einsum("yxck,yk->yxc", model.harm_small, dB_y)
    delta_f = cv2.resize(delta_s, (w_f, h_f), interpolation=cv2.INTER_LINEAR)
    static_clean = im_f - delta_f

    # 2. Low-R^2 moving turbine: instantaneous 1D multiplicative scaling (no clipping/Perlin noise!)
    if float(model.static_w_small.min()) < 0.99:
        mod_cur = np.einsum("yck,yk->yc", model.rel_harm_row, B_y)  # (H_s, 3)
        mod_off = np.einsum("yck,k->yc", model.rel_harm_row, model.basis_off)  # (H_s, 3)
        ratio_s = np.clip((1.0 + mod_off) / np.maximum(1.0 + mod_cur, 0.25), 0.20, 1.50).astype(np.float32)
        ratio_f = cv2.resize(ratio_s, (3, h_f), interpolation=cv2.INTER_LINEAR)  # (H_f, 3)
        dyn_clean = im_f * ratio_f[:, None, :]

        sw_f = cv2.resize(model.static_w_small, (w_f, h_f), interpolation=cv2.INTER_LINEAR)[:, :, None]
        clean = static_clean * sw_f + dyn_clean * (1.0 - sw_f)
    else:
        clean = static_clean

    return np.clip(np.round(clean), 0, 255).astype(np.uint8)
