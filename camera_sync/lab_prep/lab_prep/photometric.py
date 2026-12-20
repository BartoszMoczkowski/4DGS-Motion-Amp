"""Two-stage photometric normalization:
1. Per-camera temporal deflickering on static non-clipped pixels.
2. Cross-camera exposure & neutral-WB harmonization via 3D/2D correspondences.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import median_filter

from .config import ColorMatchConfig, DeflickerConfig
from .io_utils import read_images_binary, read_points3D_binary
from .undistort import UndistortPlan


def _to_linear(img_bgr: np.ndarray, gamma: float) -> np.ndarray:
    return np.power(np.clip(img_bgr.astype(np.float32) / 255.0, 0.0, 1.0), gamma)


def _from_linear(lin_bgr: np.ndarray, gamma: float) -> np.ndarray:
    srgb = np.power(np.clip(lin_bgr, 0.0, 1.0), 1.0 / gamma)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


@dataclass
class TemporalGainBias:
    gains: np.ndarray   # (N, 3) float32 in BGR linear space
    biases: np.ndarray  # (N, 3) float32 in BGR linear space


@dataclass
class CrossCameraColorCalibration:
    gamma: float
    target: str
    method: str
    # Per camera: {"gain": [b, g, r], "bias": [b, g, r], "matrix": 3x3 (optional), "n_samples": int, "fallback": bool}
    cameras: dict[str, dict[str, Any]]
    global_exposure_scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "gamma": float(self.gamma),
            "target": self.target,
            "method": self.method,
            "global_exposure_scale": float(self.global_exposure_scale),
            "cameras": self.cameras,
        }

    def save_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str | Path) -> "CrossCameraColorCalibration":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            gamma=float(d["gamma"]),
            target=str(d["target"]),
            method=str(d["method"]),
            cameras=dict(d["cameras"]),
            global_exposure_scale=float(d.get("global_exposure_scale", 1.0)),
        )


# ---------------------------------------------------------------------------
# Stage A: Temporal Deflickering
# ---------------------------------------------------------------------------


def _robust_linear_gain_1d(x: np.ndarray, y: np.ndarray, min_gain: float, max_gain: float) -> float:
    """Fit pure multiplicative y ≈ g * x robustly using median ratio on mid-tones."""
    if len(x) < 50:
        return 1.0
    # Restrict to well-exposed midtones (> 0.004 linear, < 0.70 linear) to exclude
    # crushed shadows and flickering ceiling LEDs.
    valid = (x > 0.004) & (y > 0.004) & (x < 0.70) & (y < 0.70)
    if int(valid.sum()) < 50:
        return 1.0
    ratios = y[valid] / x[valid]
    g = float(np.median(ratios))
    return float(np.clip(g, min_gain, max_gain))


def fit_temporal_deflicker(
    frame_paths: list[Path],
    static_mask: np.ndarray,
    cfg: DeflickerConfig,
    undistort_plan: UndistortPlan | None = None,
    homographies: list[np.ndarray] | None = None,
    ref_idx: int = 0,
    workers: int = 8,
) -> TemporalGainBias:
    """Fit per-frame linear (gain, bias) anchoring every frame to ref_idx on static pixels."""
    n = len(frame_paths)
    if not cfg.enabled or n <= 1:
        return TemporalGainBias(
            gains=np.ones((n, 3), dtype=np.float32),
            biases=np.zeros((n, 3), dtype=np.float32),
        )

    sample0 = cv2.imread(str(frame_paths[ref_idx]))
    if sample0 is None:
        raise RuntimeError(f"Failed to read {frame_paths[ref_idx]}")
    full_h, full_w = sample0.shape[:2]
    work_w = min(cfg.work_width, full_w) if cfg.work_width else full_w
    work_h = int(round(full_h * work_w / full_w))
    scale_s = work_w / float(full_w)
    S_down = np.diag([scale_s, scale_s, 1.0])
    S_up = np.diag([1.0 / scale_s, 1.0 / scale_s, 1.0])
    small_maps = undistort_plan.make_scaled_maps(work_w, work_h) if undistort_plan is not None else None

    def _load_small(idx: int) -> np.ndarray:
        im = cv2.imread(str(frame_paths[idx]))
        if im is None:
            raise RuntimeError(f"Failed to read {frame_paths[idx]}")
        if small_maps is not None:
            im = cv2.remap(im, small_maps[0], small_maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        elif im.shape[1] != work_w or im.shape[0] != work_h:
            im = cv2.resize(im, (work_w, work_h), interpolation=cv2.INTER_AREA)
        if homographies is not None and not np.allclose(homographies[idx], np.eye(3), atol=1e-6):
            H_s = S_down @ homographies[idx] @ S_up
            H_s /= H_s[2, 2]
            im = cv2.warpPerspective(im, H_s, (work_w, work_h))
        return im

    ref_im = _load_small(ref_idx)
    rh, rw = ref_im.shape[:2]
    mask_s = cv2.resize(static_mask, (rw, rh), interpolation=cv2.INTER_NEAREST) > 127
    ref_valid = mask_s & (ref_im.min(axis=2) >= cfg.clip_low) & (ref_im.max(axis=2) <= cfg.clip_high)
    ref_lin = _to_linear(ref_im, cfg.gamma)

    def _fit_one(idx: int) -> tuple[np.ndarray, np.ndarray]:
        if idx == ref_idx:
            return np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
        cur_im = _load_small(idx)
        valid = ref_valid & (cur_im.min(axis=2) >= cfg.clip_low) & (cur_im.max(axis=2) <= cfg.clip_high)
        if int(valid.sum()) < 200:
            return np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
        cur_lin = _to_linear(cur_im, cfg.gamma)
        g_out = np.ones(3, dtype=np.float32)
        b_out = np.zeros(3, dtype=np.float32)
        for ch in range(3):
            g_out[ch] = _robust_linear_gain_1d(cur_lin[valid, ch], ref_lin[valid, ch], cfg.min_gain, cfg.max_gain)
        return g_out, b_out

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(_fit_one, range(n)))

    gains = np.stack([r[0] for r in results], axis=0)
    biases = np.stack([r[1] for r in results], axis=0)

    if cfg.smooth_window and cfg.smooth_window >= 3 and n >= cfg.smooth_window:
        win = int(cfg.smooth_window) | 1
        for ch in range(3):
            gains[:, ch] = median_filter(gains[:, ch], size=win, mode="nearest")
            biases[:, ch] = median_filter(biases[:, ch], size=win, mode="nearest")

    return TemporalGainBias(gains=gains, biases=biases)


# ---------------------------------------------------------------------------
# Stage B: Cross-Camera Color & Exposure Harmonization
# ---------------------------------------------------------------------------


def _sample_patch_linear(
    img_bgr: np.ndarray,
    x: float,
    y: float,
    radius: int,
    clip_low: int,
    clip_high: int,
    gamma: float,
) -> np.ndarray | None:
    h, w = img_bgr.shape[:2]
    ix, iy = int(round(x)), int(round(y))
    if ix - radius < 0 or ix + radius >= w or iy - radius < 0 or iy + radius >= h:
        return None
    patch = img_bgr[iy - radius : iy + radius + 1, ix - radius : ix + radius + 1]
    med = np.median(patch.reshape(-1, 3), axis=0)
    if med.min() < clip_low or med.max() > clip_high:
        return None
    return np.power(med.astype(np.float64) / 255.0, gamma)


def _extract_correspondences_from_colmap(
    ref_images: dict[str, np.ndarray],
    sparse_dir: Path,
    cfg: ColorMatchConfig,
) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """Extract pairwise (cam_i, cam_j, lin_bgr_i, lin_bgr_j) samples from COLMAP 3D tracks."""
    imgs = read_images_binary(sparse_dir / "images.bin")
    pts3d = read_points3D_binary(sparse_dir / "points3D.bin")

    # Map image_id -> cam_name (image1.jpg -> cam01)
    id_to_cam: dict[int, str] = {}
    for im_id, im in imgs.items():
        digits = "".join(filter(str.isdigit, Path(im["name"]).stem))
        if digits:
            cname = f"cam{int(digits):02d}"
            if cname in ref_images:
                id_to_cam[im_id] = cname

    pairs: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for pt in pts3d.values():
        if pt["error"] > 2.5 or len(pt["image_ids"]) < 2:
            continue
        obs: list[tuple[str, np.ndarray]] = []
        for im_id, p2d_idx in zip(pt["image_ids"], pt["point2D_idxs"]):
            cname = id_to_cam.get(int(im_id))
            if cname is None:
                continue
            xy = imgs[int(im_id)]["xys"][int(p2d_idx)]
            val = _sample_patch_linear(
                ref_images[cname], xy[0], xy[1], cfg.patch_radius, cfg.clip_low, cfg.clip_high, cfg.gamma
            )
            if val is not None:
                obs.append((cname, val))
        for a in range(len(obs)):
            for b in range(a + 1, len(obs)):
                if obs[a][0] != obs[b][0]:
                    pairs.append((obs[a][0], obs[b][0], obs[a][1], obs[b][1]))
    return pairs


def _extract_correspondences_pairwise_sift(
    ref_images: dict[str, np.ndarray],
    cfg: ColorMatchConfig,
    work_width: int = 1280,
) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """Fallback correspondence extractor using CLAHE-SIFT + Fundamental matrix RANSAC."""
    cams = sorted(ref_images.keys())
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    sift = cv2.SIFT_create(3000)

    feats: dict[str, tuple[list, np.ndarray, float]] = {}
    for c in cams:
        im = ref_images[c]
        h, w = im.shape[:2]
        scale = w / float(min(work_width, w))
        sw, sh = int(round(w / scale)), int(round(h / scale))
        gray = cv2.cvtColor(cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        eq = clahe.apply(gray)
        kp, des = sift.detectAndCompute(eq, None)
        if des is not None and len(des) >= 15:
            feats[c] = (kp, des, scale)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    pairs: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            ci, cj = cams[i], cams[j]
            if ci not in feats or cj not in feats:
                continue
            kpi, desi, si = feats[ci]
            kpj, desj, sj = feats[cj]
            knn = bf.knnMatch(desi, desj, k=2)
            good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.72 * n.distance]
            if len(good) < 15:
                continue
            pts_i = np.float32([kpi[m.queryIdx].pt for m in good])
            pts_j = np.float32([kpj[m.trainIdx].pt for m in good])
            _, mask = cv2.findFundamentalMat(pts_i, pts_j, cv2.USAC_MAGSAC, 2.0)
            if mask is None:
                continue
            inl = mask.ravel().astype(bool)
            for idx in np.flatnonzero(inl):
                vi = _sample_patch_linear(
                    ref_images[ci],
                    pts_i[idx, 0] * si,
                    pts_i[idx, 1] * si,
                    cfg.patch_radius,
                    cfg.clip_low,
                    cfg.clip_high,
                    cfg.gamma,
                )
                vj = _sample_patch_linear(
                    ref_images[cj],
                    pts_j[idx, 0] * sj,
                    pts_j[idx, 1] * sj,
                    cfg.patch_radius,
                    cfg.clip_low,
                    cfg.clip_high,
                    cfg.gamma,
                )
                if vi is not None and vj is not None:
                    pairs.append((ci, cj, vi, vj))
    return pairs


def _solve_global_gain_bias(
    cams: list[str],
    pairs: list[tuple[str, str, np.ndarray, np.ndarray]],
    anchor_cams: list[str],
    cfg: ColorMatchConfig,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    """Solve per-camera, per-channel multiplicative linear gains via Huber-IRLS in log-space:
        min sum_{(i,j)} rho( (log g_i - log g_j) - (log x_j - log x_i) )
            + anchor_w * sum_{a in anchor_cams} (log g_a)^2
            + reg_w * sum_i (log g_i)^2

    Pure multiplicative gains in linear RGB match physical exposure + white balance,
    preventing black-level washout and trivial gain collapse.
    """
    cam_to_idx = {c: i for i, c in enumerate(cams)}
    m = len(cams)
    counts = {c: 0 for c in cams}
    valid_pairs = []
    for ci, cj, vi, vj in pairs:
        if ci in cam_to_idx and cj in cam_to_idx and vi.min() > 0.005 and vj.min() > 0.005:
            counts[ci] += 1
            counts[cj] += 1
            valid_pairs.append((cam_to_idx[ci], cam_to_idx[cj], vi, vj))

    gains = {c: np.ones(3, dtype=np.float64) for c in cams}
    biases = {c: np.zeros(3, dtype=np.float64) for c in cams}
    if not valid_pairs:
        return gains, biases, counts

    valid_anchors = [cam_to_idx[c] for c in anchor_cams if c in cam_to_idx]
    if not valid_anchors:
        valid_anchors = [m - 1]

    anchor_w = max(50.0, len(valid_pairs) * 0.25)
    reg_w = max(1e-4, float(cfg.reg_strength))
    huber_delta = 0.20  # ~22% linear ratio threshold for downweighting specular outliers

    idx_i = np.array([p[0] for p in valid_pairs], dtype=np.int32)
    idx_j = np.array([p[1] for p in valid_pairs], dtype=np.int32)
    vi_arr = np.stack([p[2] for p in valid_pairs], axis=0)
    vj_arr = np.stack([p[3] for p in valid_pairs], axis=0)

    for ch in range(3):
        target_diff = np.log(vj_arr[:, ch]) - np.log(vi_arr[:, ch])
        weights = np.ones(len(valid_pairs), dtype=np.float64)
        sol = np.zeros(m, dtype=np.float64)

        for _ in range(5):
            A = np.zeros((m, m), dtype=np.float64)
            rhs = np.zeros(m, dtype=np.float64)

            for k in range(len(valid_pairs)):
                i, j, w, d = int(idx_i[k]), int(idx_j[k]), float(weights[k]), float(target_diff[k])
                A[i, i] += w
                A[j, j] += w
                A[i, j] -= w
                A[j, i] -= w
                rhs[i] += w * d
                rhs[j] -= w * d

            for ia in valid_anchors:
                A[ia, ia] += anchor_w
            for i in range(m):
                A[i, i] += reg_w

            sol = np.linalg.solve(A, rhs)
            res = np.abs((sol[idx_i] - sol[idx_j]) - target_diff)
            weights = np.where(res <= huber_delta, 1.0, huber_delta / np.maximum(res, 1e-6))

        for c, i in cam_to_idx.items():
            # Keep relative WB ratios unclamped here (wide physical guardrail [0.05, 25.0]);
            # final exposure scaling + ratio-preserving clamping happens in fit_cross_camera_color.
            gains[c][ch] = float(np.clip(np.exp(sol[i]), 0.05, 25.0))

    return gains, biases, counts


def _lab_reinhard_gain_bias_fallback(
    src_bgr: np.ndarray,
    target_bgr: np.ndarray,
    cfg: ColorMatchConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Fallback per-channel multiplicative linear gain using robust median ratio."""
    s_lin = _to_linear(src_bgr, cfg.gamma).reshape(-1, 3)
    t_lin = _to_linear(target_bgr, cfg.gamma).reshape(-1, 3)
    s_mask = (src_bgr.reshape(-1, 3).min(axis=1) >= cfg.clip_low) & (src_bgr.reshape(-1, 3).max(axis=1) <= cfg.clip_high)
    t_mask = (target_bgr.reshape(-1, 3).min(axis=1) >= cfg.clip_low) & (target_bgr.reshape(-1, 3).max(axis=1) <= cfg.clip_high)
    s_ok = s_lin[s_mask] if s_mask.sum() > 200 else s_lin
    t_ok = t_lin[t_mask] if t_mask.sum() > 200 else t_lin

    g = np.ones(3, dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for ch in range(3):
        s_med = float(np.median(s_ok[:, ch]))
        t_med = float(np.median(t_ok[:, ch]))
        g[ch] = np.clip(t_med / max(s_med, 1e-4), 0.05, 25.0)
    return g, b


def fit_cross_camera_color(
    ref_images: dict[str, np.ndarray],
    cfg: ColorMatchConfig,
    sparse_dir: Path | None = None,
) -> CrossCameraColorCalibration:
    """Fit global cross-camera exposure & neutral-WB calibration."""
    cams = sorted(ref_images.keys())
    if not cfg.enabled or len(cams) <= 1:
        return CrossCameraColorCalibration(
            gamma=cfg.gamma,
            target=cfg.target,
            method="identity",
            cameras={c: {"gain": [1.0, 1.0, 1.0], "bias": [0.0, 0.0, 0.0], "n_samples": 0, "fallback": False} for c in cams},
        )

    # Determine WB anchor cameras
    if cfg.target in ref_images:
        anchor_cams = [cfg.target]
    else:
        anchor_cams = [c for c in cfg.neutral_cams if c in ref_images]
        if not anchor_cams:
            # Auto-pick brightest non-clipped camera as neutral reference
            anchor_cams = [max(cams, key=lambda c: float(ref_images[c].mean()))]

    pairs: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    if cfg.method.startswith("correspondence"):
        if sparse_dir is not None and (sparse_dir / "points3D.bin").is_file():
            pairs = _extract_correspondences_from_colmap(ref_images, sparse_dir, cfg)
        if len(pairs) < cfg.min_correspondences * len(cams) // 2:
            pairs.extend(_extract_correspondences_pairwise_sift(ref_images, cfg))

    gains, biases, counts = _solve_global_gain_bias(cams, pairs, anchor_cams, cfg)

    # Fallback for any isolated camera with too few correspondences
    anchor_ref_img = ref_images[anchor_cams[0]]
    fallbacks: dict[str, bool] = {}
    for c in cams:
        if cfg.method == "lab_reinhard" or counts.get(c, 0) < cfg.min_correspondences:
            if c in anchor_cams:
                gains[c] = np.ones(3, dtype=np.float64)
                biases[c] = np.zeros(3, dtype=np.float64)
            else:
                g_fb, b_fb = _lab_reinhard_gain_bias_fallback(ref_images[c], anchor_ref_img, cfg)
                gains[c], biases[c] = g_fb, b_fb
            fallbacks[c] = True
        else:
            fallbacks[c] = False

    # If target is neutral_wb_midpoint, apply a single pure-scalar exposure scale
    # across ALL cameras & ALL channels: preserves neutral WB and cross-camera match
    # identically, while balancing dynamic range between dark cams and bright cams!
    global_exp_scale = 1.0
    if cfg.target == "neutral_wb_midpoint":
        cam_mean_gains = [float(np.mean(gains[c])) for c in cams]
        g_geo = float(np.exp(np.mean(np.log(np.clip(cam_mean_gains, 0.1, 25.0)))))
        if g_geo > 1.10:
            global_exp_scale = float(np.clip(1.0 / np.sqrt(g_geo), 0.30, 1.0))
        elif g_geo < 0.90:
            global_exp_scale = float(np.clip(1.0 / np.sqrt(g_geo), 1.0, 1.8))

    cam_entries: dict[str, dict[str, Any]] = {}
    max_g_cap = max(cfg.max_gain, 6.0)
    for c in cams:
        g_scaled = gains[c] * global_exp_scale
        # Preserve R:G:B white-balance ratio if any single channel exceeds max_g_cap
        peak = float(np.max(g_scaled))
        if peak > max_g_cap:
            g_scaled = g_scaled * (max_g_cap / peak)
        g_final = np.clip(g_scaled, cfg.min_gain * 0.5, max_g_cap)
        b_final = np.zeros(3, dtype=np.float64)
        cam_entries[c] = {
            "gain": [round(float(v), 5) for v in g_final],
            "bias": [round(float(v), 5) for v in b_final],
            "n_samples": int(counts.get(c, 0)),
            "fallback": bool(fallbacks[c]),
        }

    return CrossCameraColorCalibration(
        gamma=cfg.gamma,
        target=cfg.target,
        method=cfg.method,
        cameras=cam_entries,
        global_exposure_scale=round(global_exp_scale, 5),
    )


def apply_photometric(
    img_bgr: np.ndarray,
    deflicker_gain: np.ndarray | None = None,
    deflicker_bias: np.ndarray | None = None,
    color_gain: np.ndarray | None = None,
    color_bias: np.ndarray | None = None,
    gamma: float = 2.2,
) -> np.ndarray:
    """Apply fused temporal deflickering + cross-camera color calibration via 256-entry LUT.

    Mathematically identical to float32 linear-RGB transform, but ~30x faster at 3200x1800.
    """
    x = np.power(np.arange(256, dtype=np.float32) / 255.0, gamma)  # (256,)
    lut = np.empty((256, 1, 3), dtype=np.uint8)
    for ch in range(3):
        y = x.copy()
        if deflicker_gain is not None and deflicker_bias is not None:
            y = y * float(deflicker_gain[ch]) + float(deflicker_bias[ch])
        if color_gain is not None and color_bias is not None:
            y = y * float(color_gain[ch]) + float(color_bias[ch])
        srgb = np.power(np.clip(y, 0.0, 1.0), 1.0 / gamma)
        lut[:, 0, ch] = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)
    return cv2.LUT(img_bgr, lut)
