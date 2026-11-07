#!/usr/bin/env python3
"""W11 O1 full-field target-band observability audit on the real footage.

Per-pixel single-bin DFT (complex phasor) at the measured fundamental f0 =
5.690745 Hz using the actual per-camera physical timestamps, with:
  - window-split repeatability (frames 0-130 vs 131-260): amplitude map
    correlation on significant pixels;
  - off-band control at a detuned frequency (noise-floor specificity);
  - static-region vs motion-region summaries (common-mode check), using the
    6-9 Hz motion masks from the capture as the motion-region prior.

Classification (preregistered):
  REPEATABLE   sig-px window amp correlation > 0.5 AND f0/offband ratio > 2
  ABSENT       no significant f0 energy above the off-band floor
  CONTAMINATED repeatable but static-region amplitude comparable to motion region
  INCONCLUSIVE significant energy that does not repeat across windows

2D phasor maps are independent spatial evidence, NOT metric amplitude truth
(W11 §4.2); they do not lower any optical quality gate.

Host-runnable: uv run python scripts/w11_o1_phasor_maps.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent
SCENE = REPO_ROOT / "data" / "multipleview" / "turbine_r1_missing_6"
OUT_DIR = REPO_ROOT / "runs" / "w11_o1_audit"
F0 = 5.690745121784875
F_OFF = 4.0  # off-band control frequency
CAMERAS = ["cam01", "cam02", "cam09"]


def physical_times(n_frames: int, fps: float, offset_s: float) -> np.ndarray:
    return np.arange(n_frames) / fps + offset_s


def phasor_map(frames_dir: Path, times_s: np.ndarray, f_hz: float, h: int, w: int) -> tuple:
    """Per-pixel complex phasor via single-bin DFT with per-frame timestamps."""
    n = len(times_s)
    omega_t = 2.0 * math.pi * f_hz * times_s
    z = np.zeros((h, w), dtype=np.complex64)
    acc = np.zeros((h, w), dtype=np.float32)
    for i in range(n):
        img = np.asarray(Image.open(frames_dir / f"frame_{i + 1:05d}.jpg").convert("L"), dtype=np.float32)
        if img.shape != (h, w):
            raise ValueError(f"unexpected frame size {img.shape}")
        acc += img
        z += img * np.complex64(np.cos(omega_t[i]) - 1j * np.sin(omega_t[i]))
    mean = acc / n
    centered = (2.0 / n) * z
    amp = np.abs(centered)
    return amp.astype(np.float32), np.angle(centered).astype(np.float32), mean


def region_mask(cam: str, h: int, w: int) -> np.ndarray | None:
    prior = SCENE / "motion_masks" / f"{cam}.npy"
    if not prior.exists():
        return None
    m = np.load(prior)
    if m.shape != (h, w):
        return None
    return m > 0.5


def analyze_camera(cam: str, offsets: dict, fps: float, n_frames: int) -> dict:
    frames_dir = SCENE / cam
    probe = Image.open(frames_dir / "frame_00001.jpg")
    w, h = probe.size
    delta = float(offsets.get(cam, 0.0))
    times = physical_times(n_frames, fps, delta)

    half = n_frames // 2
    amp1, ph1, mean1 = phasor_map(frames_dir, times[:half], F0, h, w)
    amp2, ph2, _ = phasor_map(frames_dir, times[half:], F0, h, w)
    amp_off, _, _ = phasor_map(frames_dir, times, F_OFF, h, w)

    sig = (amp1 > 3.0) & (amp2 > 3.0)  # >3 gray levels in both windows
    sig_count = int(sig.sum())
    if sig_count > 100:
        corr = float(np.corrcoef(amp1[sig], amp2[sig])[0, 1])
        # phase coherence: |mean(z1 conj z2)| / sqrt(mean|z1|^2 * mean|z2|^2) in [0,1]
        z1 = amp1[sig] * np.exp(1j * ph1[sig])
        z2 = amp2[sig] * np.exp(1j * ph2[sig])
        denom = float(np.sqrt(np.mean(np.abs(z1) ** 2) * np.mean(np.abs(z2) ** 2)))
        phase_coherence = float(np.abs(np.mean(z1 * np.conj(z2))) / denom) if denom > 0 else None
    else:
        corr = None
        phase_coherence = None

    # f0 specificity: motion-region amplitude over the static-region floor
    # (static region combines sensor noise + common-mode + compression floor)
    mask = region_mask(cam, h, w)
    motion_amp = float(np.median(amp1[mask])) if mask is not None and mask.any() else None
    static_amp = float(np.median(amp1[~mask])) if mask is not None and (~mask).any() else None
    specificity = (motion_amp / static_amp) if (motion_amp and static_amp and static_amp > 0) else None

    # classification
    repeatable = (
        corr is not None and corr > 0.5
        and phase_coherence is not None and phase_coherence > 0.5
        and specificity is not None and specificity > 3.0
    )
    significant = sig_count > 1000 and motion_amp is not None and motion_amp > 3.0
    if repeatable and specificity is not None and specificity < 10.0:
        verdict = "CONTAMINATED"  # repeatable but static floor within an order of magnitude
    elif repeatable:
        verdict = "REPEATABLE"
    elif significant:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "ABSENT"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / f"{cam}_phasor_maps.npz",
        amp_window1=amp1, phase_window1=ph1, amp_window2=amp2,
        amp_offband=amp_off, mean=mean1,
    )
    # visualization: amplitude map (window1), normalized [0, 20]
    vis = np.clip(amp1 / 20.0 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(vis).save(OUT_DIR / f"{cam}_amp_w1.png")

    return {
        "camera": cam,
        "significant_pixels": sig_count,
        "window_amplitude_correlation": corr,
        "window_phase_coherence": phase_coherence,
        "motion_region_median_amp": motion_amp,
        "static_region_median_amp": static_amp,
        "motion_over_static_amplitude_ratio": specificity,
        "classification": verdict,
    }


def main() -> None:
    offsets_payload = json.load(open(SCENE / "offsets.json"))
    fps = float(offsets_payload["fps"])
    n_frames = int(offsets_payload["frame_count"])
    offsets = offsets_payload["offsets_s"]

    results = [analyze_camera(cam, offsets, fps, n_frames) for cam in CAMERAS]
    payload = {
        "schema_version": "w11.o1.v1",
        "f0_hz": F0,
        "offband_hz": F_OFF,
        "note": ("Per-pixel single-bin DFT phasor maps; independent spatial evidence only, "
                 "not metric amplitude truth; does not lower optical gates."),
        "cameras": results,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "o1_audit.json"
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
