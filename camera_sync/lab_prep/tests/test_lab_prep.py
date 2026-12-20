"""CPU unit & integration tests for lab_prep using synthetic multi-camera fixtures."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from lab_prep.config import ColorMatchConfig, DebandConfig, DeflickerConfig, LabPrepConfig, StabilizeConfig
from lab_prep.deband import apply_deband_frame, fit_camera_deband_profiles
from lab_prep.look_match import Lut3D, apply_chroma_denoise, fit_idt_3dlut, fit_mkl_tone_lut
from lab_prep.masks import estimate_static_mask_from_frames
from lab_prep.photometric import (
    apply_photometric,
    fit_cross_camera_color,
    fit_temporal_deflicker,
)
from lab_prep.pipeline import prepare_capture
from lab_prep.stabilize import (
    FrameTrack,
    apply_drift_policy,
    estimate_camera_stabilization,
)
from lab_prep.undistort import build_undistort_plan, intrinsics_from_simple_radial


def _make_textured_bg(h: int = 360, w: int = 640, seed: int = 0) -> np.ndarray:
    """Create a rich static background with crisp geometric & textured features."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 110, dtype=np.uint8)
    # Draw aluminum-extrusion-like grid + random textured patches
    for x in range(20, w, 60):
        cv2.line(img, (x, 0), (x, h), (180, 180, 185), 2)
    for y in range(20, h, 50):
        cv2.line(img, (0, y), (w, y), (170, 175, 180), 2)
    for _ in range(90):
        cx = int(rng.integers(20, w - 20))
        cy = int(rng.integers(20, h - 20))
        r = int(rng.integers(6, 22))
        col = tuple(int(v) for v in rng.integers(40, 220, size=3))
        if rng.random() > 0.5:
            cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), col, -1)
        else:
            cv2.circle(img, (cx, cy), r, col, -1)
    # Add fine grain texture so SIFT/ORB/ECC have abundant gradients
    noise = rng.integers(-15, 16, size=(h, w, 3))
    img = np.clip(img.astype(np.int16) + noise, 20, 235).astype(np.uint8)
    return img


def _draw_spinning_rotor(img: np.ndarray, angle_deg: float) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2
    rad = np.deg2rad(angle_deg)
    dx, dy = int(round(45 * np.cos(rad))), int(round(45 * np.sin(rad)))
    cv2.line(out, (cx - dx, cy - dy), (cx + dx, cy + dy), (230, 230, 240), 14)
    cv2.circle(out, (cx, cy), 14, (40, 40, 50), -1)
    return out


def test_static_mask_excludes_rotor_and_keeps_background():
    bg = _make_textured_bg(360, 640, seed=1)
    grays = [cv2.cvtColor(_draw_spinning_rotor(bg, a), cv2.COLOR_BGR2GRAY) for a in np.linspace(0, 330, 18)]
    mask = estimate_static_mask_from_frames(grays, mad_threshold=5.0, dilate_px=12)

    h, w = mask.shape
    cx, cy = w // 2, h // 2
    # Center rotor region should be masked out (0)
    center_static_frac = float((mask[cy - 25 : cy + 25, cx - 25 : cx + 25] > 0).mean())
    # Outer background border should be mostly static (255)
    border_static_frac = float((mask[:80, :] > 0).mean())
    assert center_static_frac < 0.25, f"Rotor was not masked out: {center_static_frac}"
    assert border_static_frac > 0.90, f"Static border incorrectly masked: {border_static_frac}"


def test_stabilization_recovers_subpixel_jitter_and_large_shift(tmp_path: Path):
    bg = _make_textured_bg(360, 640, seed=2)
    h, w = bg.shape[:2]
    # True camera shifts (how the image moved relative to frame 0)
    true_shifts = [
        (0.0, 0.0, 0.0),
        (1.4, -0.8, 0.05),
        (-2.1, 1.3, -0.08),
        (2.5, 1.8, 0.12),
        (35.0, -4.0, 0.15),  # large pan!
    ]
    paths = []
    for i, (tx, ty, ang) in enumerate(true_shifts):
        im = _draw_spinning_rotor(bg, i * 40.0)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        M[0, 2] += tx
        M[1, 2] += ty
        warped = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT101)
        p = tmp_path / f"f_{i:03d}.png"
        cv2.imwrite(str(p), warped)
        paths.append(p)

    # Static mask excluding center rotor
    mask = np.full((h, w), 255, dtype=np.uint8)
    mask[h // 2 - 60 : h // 2 + 60, w // 2 - 60 : w // 2 + 60] = 0

    cfg = StabilizeConfig(method="homography_ecc", work_width=640, ecc_work_width=640)
    tracks = estimate_camera_stabilization(paths, mask, cfg, workers=2)

    # H maps frame_t -> ref, so center displacement of H should be approximately (-tx, -ty)
    for (tx, ty, _), tr in zip(true_shifts, tracks):
        err = np.hypot(tr.dx_px + tx, tr.dy_px + ty)
        assert err < 0.5, f"Frame {tr.frame_idx}: expected ({-tx}, {-ty}), got ({tr.dx_px:.2f}, {tr.dy_px:.2f})"


def test_drift_policy_trims_stable_window_on_large_shift():
    # 100 frames: cam01 stable for frames 0..69 (0..1px), then jumps +60px at frame 70..99
    tracks_c1 = []
    tracks_c2 = []
    for i in range(100):
        dx = 0.5 if i < 70 else 60.0
        H = np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        tracks_c1.append(FrameTrack(i, H, dx, 0.0, 0.0, 100, True, True))
        tracks_c2.append(FrameTrack(i, np.eye(3), 0.2, 0.1, 0.0, 100, True, True))

    cfg = StabilizeConfig(max_shift_px=15.0, large_drift_policy="trim_stable_window", min_stable_frames=40)
    res = apply_drift_policy({"cam01": tracks_c1, "cam02": tracks_c2}, cfg, 640, 360)
    assert res["action"] == "trim_stable_window"
    assert res["start_frame_idx"] == 0
    assert res["end_frame_idx"] == 69
    assert len(res["tracks"]["cam01"]) == 70


def test_temporal_deflicker_removes_exposure_drift(tmp_path: Path):
    bg = _make_textured_bg(240, 320, seed=3)
    mask = np.full((240, 320), 255, dtype=np.uint8)
    factors = [1.0, 0.82, 0.90, 1.15, 1.08, 0.85]
    paths = []
    for i, f in enumerate(factors):
        im = np.clip(bg.astype(np.float32) * f, 0, 255).astype(np.uint8)
        p = tmp_path / f"f_{i:03d}.png"
        cv2.imwrite(str(p), im)
        paths.append(p)

    cfg = DeflickerConfig(enabled=True, work_width=320, smooth_window=0)
    df = fit_temporal_deflicker(paths, mask, cfg, workers=2)

    ref_L = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB)[:, :, 0].mean()
    for i, p in enumerate(paths):
        im = cv2.imread(str(p))
        fixed = apply_photometric(im, deflicker_gain=df.gains[i], deflicker_bias=df.biases[i], gamma=cfg.gamma)
        fixed_L = cv2.cvtColor(fixed, cv2.COLOR_BGR2LAB)[:, :, 0].mean()
        assert abs(fixed_L - ref_L) < 1.5, f"Frame {i}: residual L error {abs(fixed_L - ref_L):.2f}"


def test_cross_camera_color_harmonization_reduces_blue_cast_and_exposure_gap():
    base = _make_textured_bg(360, 640, seed=4)
    # Create 4 overlapping views (slight horizontal shifts) where cam01 & cam02 are dark+blue
    # and cam03 & cam04 are neutral & bright.
    def shift_img(im, dx):
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        return cv2.warpAffine(im, M, (im.shape[1], im.shape[0]), borderMode=cv2.BORDER_REFLECT101)

    v1 = shift_img(base, 0)
    v2 = shift_img(base, 12)
    v3 = shift_img(base, -10)
    v4 = shift_img(base, 6)

    # Dark + blue-cast transform in BGR linear space (B high, G medium, R very low)
    def degrade_dark_blue(im):
        lin = np.power(im.astype(np.float32) / 255.0, 2.2)
        lin *= np.array([0.55, 0.38, 0.25], dtype=np.float32).reshape(1, 1, 3)
        return np.clip(np.round(np.power(lin, 1.0 / 2.2) * 255.0), 0, 255).astype(np.uint8)

    ref_imgs = {
        "cam01": degrade_dark_blue(v1),
        "cam02": degrade_dark_blue(v2),
        "cam03": v3,
        "cam04": v4,
    }
    cfg = ColorMatchConfig(
        method="correspondence_gain_bias",
        target="neutral_wb_midpoint",
        neutral_cams=["cam03", "cam04"],
        min_correspondences=15,
    )
    cal = fit_cross_camera_color(ref_imgs, cfg, sparse_dir=None)

    # Measure LAB spread before vs after on central crop
    def lab_mean(im):
        return cv2.cvtColor(im[40:-40, 40:-40], cv2.COLOR_BGR2LAB).astype(np.float32).mean(axis=(0, 1))

    raw_L = [lab_mean(im)[0] for im in ref_imgs.values()]
    clean_imgs = {
        c: apply_photometric(
            im,
            color_gain=np.array(cal.cameras[c]["gain"], dtype=np.float32),
            color_bias=np.array(cal.cameras[c]["bias"], dtype=np.float32),
            gamma=cal.gamma,
        )
        for c, im in ref_imgs.items()
    }
    clean_L = [lab_mean(im)[0] for im in clean_imgs.values()]
    clean_b = [lab_mean(im)[2] for im in clean_imgs.values()]

    assert (max(clean_L) - min(clean_L)) < 0.25 * (max(raw_L) - min(raw_L))
    assert (max(clean_b) - min(clean_b)) < 5.0


def test_fused_undistort_plus_homography_single_pass():
    im = _make_textured_bg(360, 640, seed=5)
    intr = intrinsics_from_simple_radial(640, 360, [370.0, 320.0, 180.0, -0.20])
    plan = build_undistort_plan(intr, alpha=0.0)

    H = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    fused = plan.remap_with_homography(im, H)
    two_step = cv2.warpPerspective(plan.remap(im), H, (640, 360))

    # Interior pixels should match closely (single remap is actually slightly sharper!)
    diff = np.abs(fused[20:-20, 20:-20].astype(np.float32) - two_step[20:-20, 20:-20].astype(np.float32)).mean()
    assert diff < 3.0


def test_end_to_end_prepare_capture_skip_colmap(tmp_path: Path):
    cap_dir = tmp_path / "synth_capture"
    synced = cap_dir / "synced_output" / "synced"
    base = _make_textured_bg(240, 320, seed=6)
    for fi in range(1, 6):
        fdir = synced / f"frame_{fi:06d}"
        fdir.mkdir(parents=True)
        for ci, c in enumerate(["cam01", "cam02"]):
            im = _draw_spinning_rotor(base, fi * 25.0)
            if c == "cam01":
                im = np.clip(im.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
            cv2.imwrite(str(fdir / f"{c}.jpg"), im)

    out_dir = tmp_path / "out_clean"
    cfg = LabPrepConfig()
    cfg.undistort.intrinsics_source = "dahua_default"
    cfg.undistort.prior_params = [200.0, 160.0, 120.0, -0.1]
    cfg.static_mask.work_width = 320
    cfg.stabilize.work_width = 320
    cfg.stabilize.ecc_work_width = 320
    cfg.color_match.neutral_cams = ["cam02"]
    cfg.export.workers = 2

    manifest = prepare_capture(cap_dir, out_dir, cfg=cfg, skip_colmap=True)
    assert manifest["num_frames_exported"] == 5
    assert (out_dir / "cam01" / "frame_00001.jpg").is_file()
    assert (out_dir / "cam02" / "frame_00005.jpg").is_file()
    assert (out_dir / "prep_manifest.json").is_file()
    assert (out_dir / "qa" / "contact_sheet_clean_f1.jpg").is_file()
    assert (out_dir / "valid_masks" / "cam01.png").is_file()


def test_rolling_shutter_debanding_removes_3cycle_wave(tmp_path: Path):
    bg = _make_textured_bg(240, 320, seed=10)
    h, w = bg.shape[:2]
    y = np.linspace(0, 2 * np.pi, h, endpoint=False)
    paths = []
    # Inject scrolling 3-cycle/frame + 6-cycle/frame banding wave in linear light
    dec = np.power(np.arange(256, dtype=np.float32) / 255.0, 2.2)
    for fi in range(24):
        im = _draw_spinning_rotor(bg, fi * 15.0)
        phase = 2 * np.pi * fi / 24.0
        wave_b = 1.0 + 0.35 * np.sin(3 * y + phase) + 0.12 * np.sin(6 * y + 2 * phase)
        wave_g = 1.0 + 0.18 * np.sin(3 * y + phase)
        wave_r = 1.0 + 0.06 * np.sin(3 * y + phase)
        lin = dec[im]
        lin[:, :, 0] *= wave_b[:, None]
        lin[:, :, 1] *= wave_g[:, None]
        lin[:, :, 2] *= wave_r[:, None]
        banded = np.clip(np.round(np.power(np.clip(lin, 0, 1), 1.0 / 2.2) * 255.0), 0, 255).astype(np.uint8)
        p = tmp_path / f"f_{fi:03d}.png"
        cv2.imwrite(str(p), banded)
        paths.append(p)

    mask = np.full((h, w), 255, dtype=np.uint8)
    mask[h // 2 - 50 : h // 2 + 50, w // 2 - 50 : w // 2 + 50] = 0
    cfg = DebandConfig(sample_frames=24, work_width=320, work_height=240, num_harmonics=4)
    phases, model = fit_camera_deband_profiles(paths, cfg, workers=2)

    im0 = cv2.imread(str(paths[0]))
    im6 = cv2.imread(str(paths[6]))
    d0 = apply_deband_frame(im0, float(phases[0]), model)
    d6 = apply_deband_frame(im6, float(phases[6]), model)

    static = mask > 0
    raw_row_diff = [float((im6[r, static[r], 0].astype(np.float32) - im0[r, static[r], 0].astype(np.float32)).mean()) for r in range(h)]
    deb_row_diff = [float((d6[r, static[r], 0].astype(np.float32) - d0[r, static[r], 0].astype(np.float32)).mean()) for r in range(h)]
    raw_std = float(np.std(raw_row_diff))
    deb_std = float(np.std(deb_row_diff))
    assert deb_std < 0.10 * raw_std, f"Debanding insufficient: raw={raw_std:.2f} -> deb={deb_std:.2f}"


def test_mkl_tone_and_idt_3dlut_match_crushed_blue_source_and_cube_roundtrip(tmp_path: Path):
    tgt = _make_textured_bg(240, 320, seed=11)
    # Synthesize crushed-shadow, over-saturated, blue-cast source image
    lin = np.power(tgt.astype(np.float32) / 255.0, 3.2)  # steep shadow crush
    lin[:, :, 0] *= 1.15  # blue dominant
    lin[:, :, 1] *= 0.45
    lin[:, :, 2] *= 0.20
    src = np.clip(np.round(np.power(np.clip(lin, 0, 1), 1.0 / 2.2) * 255.0), 0, 255).astype(np.uint8)

    tgt_lab = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_L50 = float(np.percentile(tgt_lab[:, :, 0], 50))
    tgt_b = float(tgt_lab[:, :, 2].mean())

    for name, lut in [
        ("mkl_tone", fit_mkl_tone_lut(src, [tgt], lut_size=17)),
        ("idt_3dlut", fit_idt_3dlut(src, [tgt], lut_size=17, n_iters=12)),
    ]:
        out = lut.apply_bgr(src)
        out_lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
        out_L50 = float(np.percentile(out_lab[:, :, 0], 50))
        out_b = float(out_lab[:, :, 2].mean())
        assert abs(out_L50 - tgt_L50) < 12.0, f"{name}: L50 mismatch {out_L50:.1f} vs {tgt_L50:.1f}"
        assert abs(out_b - tgt_b) < 8.0, f"{name}: b* cast mismatch {out_b:.1f} vs {tgt_b:.1f}"

        cube_path = tmp_path / f"{name}.cube"
        lut.save_cube(cube_path)
        reloaded = Lut3D.load_cube(cube_path)
        assert np.allclose(lut.table, reloaded.table, atol=1e-5)

    # Smoke-test chroma-only denoise preserves shape
    dn = apply_chroma_denoise(src)
    assert dn.shape == src.shape and dn.dtype == np.uint8
