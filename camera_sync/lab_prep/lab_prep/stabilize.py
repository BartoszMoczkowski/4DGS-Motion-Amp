"""Per-camera temporal geometric stabilization on undistorted frames."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import StabilizeConfig
from .undistort import UndistortPlan


@dataclass
class FrameTrack:
    frame_idx: int
    H: np.ndarray          # 3x3 float64 homography mapping frame_t -> ref_frame (full-res undistorted)
    dx_px: float           # center displacement in full-res px
    dy_px: float
    rot_deg: float
    inliers: int
    ecc_refined: bool
    ok: bool


def _homography_center_shift(H: np.ndarray, width: int, height: int) -> tuple[float, float, float]:
    """Return (dx, dy, rot_deg) at image center for homography H (frame_t -> ref)."""
    cx, cy = width * 0.5, height * 0.5
    p = H @ np.array([cx, cy, 1.0], dtype=np.float64)
    p = p / max(abs(p[2]), 1e-12)
    dx = float(p[0] - cx)
    dy = float(p[1] - cy)
    # Local Jacobian at center for rotation angle
    p_x = H @ np.array([cx + 1.0, cy, 1.0], dtype=np.float64)
    p_x = p_x / max(abs(p_x[2]), 1e-12)
    rot_deg = float(np.degrees(np.arctan2(p_x[1] - p[1], p_x[0] - p[0])))
    return dx, dy, rot_deg


def _scale_homography(H: np.ndarray, scale: float) -> np.ndarray:
    """Convert homography from work coordinates to scaled coordinates (e.g. work -> full)."""
    S = np.diag([scale, scale, 1.0])
    S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0])
    H_s = S @ H @ S_inv
    return H_s / H_s[2, 2]


def _is_valid_camera_homography(H: np.ndarray, width: int, height: int) -> bool:
    """Reject degenerate perspective homographies (hallucinated zoom/tilt from clustered features)."""
    if H is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-9:
        return False
    Hn = H / H[2, 2]
    # Check local determinant / scale at center (mounted camera does not zoom)
    det = float(Hn[0, 0] * Hn[1, 1] - Hn[0, 1] * Hn[1, 0])
    if not (0.92 <= det <= 1.08):
        return False
    # Perspective terms should be tiny for physical pan/tilt (< 1e-4 / px)
    if abs(Hn[2, 0]) > 1.5e-4 or abs(Hn[2, 1]) > 1.5e-4:
        return False
    # Corners must not map wildly outside the image
    corners = np.array([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1]], dtype=np.float64).T
    wc = Hn @ corners
    if np.any(wc[2] <= 0.1):
        return False
    wc = wc[:2] / wc[2:3]
    if float(np.max(np.abs(wc - corners[:2]))) > max(width, height) * 0.25:
        return False
    return True


def _estimate_coarse_homography(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    static_mask: np.ndarray | None,
    method: str,
    ref_orb: tuple | None = None,
) -> tuple[np.ndarray | None, int]:
    """Estimate frame_t -> ref homography using ORB (fast) with SIFT fallback and perspective guardrails."""
    h, w = ref_gray.shape[:2]
    orb = cv2.ORB_create(2500)
    bf_ham = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    if ref_orb is not None:
        kp0, des0 = ref_orb
    else:
        kp0, des0 = orb.detectAndCompute(ref_gray, static_mask)
    kp1, des1 = orb.detectAndCompute(cur_gray, static_mask)

    H = None
    inliers = 0

    def _fit_from_pts(pts_cur: np.ndarray, pts_ref: np.ndarray) -> tuple[np.ndarray | None, int]:
        if method != "affine":
            H_try, inl = cv2.findHomography(pts_cur, pts_ref, cv2.USAC_MAGSAC, 3.0)
            if H_try is not None and inl is not None and _is_valid_camera_homography(H_try, w, h):
                return H_try / H_try[2, 2], int(inl.sum())
        # Rigid similarity fallback (immune to clustered-feature perspective blowup)
        M, inl = cv2.estimateAffinePartial2D(
            pts_cur, pts_ref, method=cv2.RANSAC, ransacReprojThreshold=2.5
        )
        if M is not None and inl is not None:
            H_aff = np.vstack([M, [0.0, 0.0, 1.0]])
            if _is_valid_camera_homography(H_aff, w, h):
                return H_aff, int(inl.sum())
        return None, 0

    if des0 is not None and des1 is not None and len(des0) >= 20 and len(des1) >= 20:
        matches = sorted(bf_ham.match(des0, des1), key=lambda m: m.distance)[:500]
        if len(matches) >= 12:
            pts_ref = np.float32([kp0[m.queryIdx].pt for m in matches])
            pts_cur = np.float32([kp1[m.trainIdx].pt for m in matches])
            H, inliers = _fit_from_pts(pts_cur, pts_ref)

    # SIFT fallback if ORB had weak matches (e.g. dark or blurry frame)
    if H is None or inliers < 25:
        sift = cv2.SIFT_create(2000)
        kp0_s, des0_s = sift.detectAndCompute(ref_gray, static_mask)
        kp1_s, des1_s = sift.detectAndCompute(cur_gray, static_mask)
        if des0_s is not None and des1_s is not None and len(des0_s) >= 15 and len(des1_s) >= 15:
            bf_l2 = cv2.BFMatcher(cv2.NORM_L2)
            knn = bf_l2.knnMatch(des0_s, des1_s, k=2)
            good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
            if len(good) >= 10:
                pts_ref = np.float32([kp0_s[m.queryIdx].pt for m in good])
                pts_cur = np.float32([kp1_s[m.trainIdx].pt for m in good])
                H_s, inl_s = _fit_from_pts(pts_cur, pts_ref)
                if H_s is not None and inl_s > inliers:
                    H, inliers = H_s, inl_s

    return H, inliers


def _refine_with_ecc(
    ref_ecc: np.ndarray,
    cur_ecc: np.ndarray,
    H_init_ecc: np.ndarray,
    mask_ecc: np.ndarray | None,
    iterations: int,
    eps: float,
) -> tuple[np.ndarray, bool]:
    """Fast sub-pixel residual ECC refinement (MOTION_EUCLIDEAN) after coarse homography warp.

    Warping cur_ecc by H_init_ecc first removes large pan/perspective shift, leaving
    a <1 px residual that 3-DOF MOTION_EUCLIDEAN solves in ~3-5 iterations (~5ms).
    """
    try:
        h, w = ref_ecc.shape[:2]
        cur_warped = cv2.warpPerspective(cur_ecc, H_init_ecc, (w, h), flags=cv2.INTER_LINEAR)
        W_delta = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, min(25, int(iterations)), max(5e-4, float(eps)))
        # Find residual warp mapping ref -> cur_warped (WARP_INVERSE_MAP maps cur_warped -> ref)
        _, W_delta = cv2.findTransformECC(
            ref_ecc,
            cur_warped,
            W_delta,
            cv2.MOTION_EUCLIDEAN,
            criteria,
            inputMask=mask_ecc,
            gaussFiltSize=5,
        )
        H_delta_inv = np.vstack([W_delta.astype(np.float64), [0.0, 0.0, 1.0]])
        H_delta = np.linalg.inv(H_delta_inv)
        H_ref = H_delta @ H_init_ecc
        H_ref /= H_ref[2, 2]
        dx0, dy0, _ = _homography_center_shift(H_init_ecc, w, h)
        dx1, dy1, _ = _homography_center_shift(H_ref, w, h)
        if np.hypot(dx1 - dx0, dy1 - dy0) > 2.5:
            return H_init_ecc, False
        return H_ref, True
    except cv2.error:
        return H_init_ecc, False


def estimate_camera_stabilization(
    frame_paths: list[Path],
    static_mask: np.ndarray,
    cfg: StabilizeConfig,
    undistort_plan: UndistortPlan | None = None,
    workers: int = 8,
) -> list[FrameTrack]:
    """Estimate per-frame stabilization homographies (frame_t -> ref_frame) for one camera."""
    n = len(frame_paths)
    ref_idx = max(0, min(n - 1, cfg.ref_frame_idx - 1))

    # Determine full resolution from ref frame header
    ref_raw = cv2.imread(str(frame_paths[ref_idx]), cv2.IMREAD_GRAYSCALE)
    if ref_raw is None:
        raise RuntimeError(f"Failed to read {frame_paths[ref_idx]}")
    full_h, full_w = ref_raw.shape[:2]

    work_w = min(cfg.work_width, full_w)
    work_h = int(round(full_h * work_w / full_w))
    work_scale = full_w / float(work_w)

    ecc_w = min(min(cfg.ecc_work_width, 640), full_w)
    ecc_h = int(round(full_h * ecc_w / full_w))
    ecc_scale = full_w / float(ecc_w)

    work_maps = undistort_plan.make_scaled_maps(work_w, work_h) if undistort_plan is not None else None

    def _load_work_gray(p: Path) -> np.ndarray:
        raw = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise RuntimeError(f"Failed to read {p}")
        if work_maps is not None:
            g = cv2.remap(raw, work_maps[0], work_maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        elif raw.shape[1] != work_w or raw.shape[0] != work_h:
            g = cv2.resize(raw, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            g = raw
        # CLAHE spreads ORB/SIFT features across dark gantry regions instead of only bright lights
        return cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(g)

    ref_work = _load_work_gray(frame_paths[ref_idx])
    mask_work = cv2.resize(static_mask, (work_w, work_h), interpolation=cv2.INTER_NEAREST)

    ref_ecc = cv2.resize(ref_work, (ecc_w, ecc_h), interpolation=cv2.INTER_AREA)
    mask_ecc = cv2.resize(static_mask, (ecc_w, ecc_h), interpolation=cv2.INTER_NEAREST)

    # Precompute reference ORB features once
    orb_ref = cv2.ORB_create(2500)
    ref_orb_feats = orb_ref.detectAndCompute(ref_work, mask_work)

    def _process_one(idx: int) -> FrameTrack:
        if idx == ref_idx:
            return FrameTrack(idx, np.eye(3, dtype=np.float64), 0.0, 0.0, 0.0, 9999, False, True)

        cur_work = _load_work_gray(frame_paths[idx])

        H_work, inliers = _estimate_coarse_homography(
            ref_work, cur_work, mask_work, cfg.method, ref_orb=ref_orb_feats
        )
        if H_work is None:
            return FrameTrack(idx, np.eye(3, dtype=np.float64), 0.0, 0.0, 0.0, 0, False, False)

        H_full = _scale_homography(H_work, work_scale)
        ecc_used = False

        if cfg.method == "homography_ecc":
            cur_ecc = cv2.resize(cur_work, (ecc_w, ecc_h), interpolation=cv2.INTER_AREA)
            H_init_ecc = _scale_homography(H_full, 1.0 / ecc_scale)
            H_ref_ecc, ecc_used = _refine_with_ecc(
                ref_ecc, cur_ecc, H_init_ecc, mask_ecc, cfg.ecc_iterations, cfg.ecc_eps
            )
            if ecc_used:
                H_full = _scale_homography(H_ref_ecc, ecc_scale)

        dx, dy, rot = _homography_center_shift(H_full, full_w, full_h)
        return FrameTrack(idx, H_full, dx, dy, rot, inliers, ecc_used, True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        tracks = list(pool.map(_process_one, range(n)))

    return tracks


def find_longest_stable_window(
    all_tracks: dict[str, list[FrameTrack]],
    max_shift_px: float,
    width: int,
    height: int,
) -> tuple[int, int]:
    """Find the longest contiguous [start, end] (inclusive) frame window where
    every camera stays within `max_shift_px` of its pose at `start`.
    """
    cams = sorted(all_tracks.keys())
    n = len(all_tracks[cams[0]])
    # Extract (N, 2) center positions per camera in ref coordinates
    # Since H_t maps frame_t -> ref, center of frame_t shifts by (dx_t, dy_t).
    # Relative shift between frame_t and frame_s is approximated closely by (dx_t - dx_s, dy_t - dy_s).
    coords = {
        c: np.array([[tr.dx_px, tr.dy_px] for tr in all_tracks[c]], dtype=np.float64)
        for c in cams
    }

    best_start, best_end = 0, 0
    for s in range(n):
        if n - s <= (best_end - best_start + 1):
            break
        # Find farthest e >= s where all cams stay within max_shift_px of frame s
        # Vectorized across all cameras
        ok = np.ones(n - s, dtype=bool)
        for c in cams:
            diff = coords[c][s:] - coords[c][s : s + 1]
            dist = np.hypot(diff[:, 0], diff[:, 1])
            ok &= dist <= max_shift_px
        # First False after s ends the contiguous window
        bad = np.flatnonzero(~ok)
        e = (s + int(bad[0]) - 1) if len(bad) > 0 else (n - 1)
        if (e - s) > (best_end - best_start):
            best_start, best_end = s, e

    return best_start, best_end


def apply_drift_policy(
    all_tracks: dict[str, list[FrameTrack]],
    cfg: StabilizeConfig,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Apply two-tier drift policy across all cameras.

    - Shifts <= cfg.max_shift_px -> stabilize_and_mask (all frames kept).
    - Shifts > cfg.max_shift_px -> cfg.large_drift_policy:
        * trim_stable_window: trim to longest contiguous stable window and re-anchor homographies.
        * drop_camera: drop offending cameras.
        * stabilize_and_mask: keep all frames and flag.
    """
    cams = sorted(all_tracks.keys())
    n = len(all_tracks[cams[0]])
    per_cam_max = {
        c: float(max(np.hypot(tr.dx_px, tr.dy_px) for tr in all_tracks[c]))
        for c in cams
    }
    excessive_cams = [c for c, d in per_cam_max.items() if d > cfg.max_shift_px]

    start_idx, end_idx = 0, n - 1
    kept_cams = list(cams)
    action = "stabilize_and_mask"

    if excessive_cams:
        if cfg.large_drift_policy == "trim_stable_window":
            ws, we = find_longest_stable_window(all_tracks, cfg.max_shift_px, width, height)
            if (we - ws + 1) >= cfg.min_stable_frames:
                start_idx, end_idx = ws, we
                action = "trim_stable_window"
            else:
                action = "stabilize_and_mask_fallback_short_window"
        elif cfg.large_drift_policy == "drop_camera":
            kept_cams = [c for c in cams if c not in excessive_cams]
            action = "drop_camera"
        else:
            action = "stabilize_and_mask"

    # Re-anchor homographies to start_idx if trimmed
    final_tracks: dict[str, list[FrameTrack]] = {}
    for c in kept_cams:
        sliced = all_tracks[c][start_idx : end_idx + 1]
        if start_idx > 0:
            H_anchor_inv = np.linalg.inv(sliced[0].H)
            reanchored: list[FrameTrack] = []
            for new_i, tr in enumerate(sliced):
                H_new = H_anchor_inv @ tr.H
                H_new /= H_new[2, 2]
                dx, dy, rot = _homography_center_shift(H_new, width, height)
                reanchored.append(
                    FrameTrack(
                        frame_idx=tr.frame_idx,
                        H=H_new,
                        dx_px=dx,
                        dy_px=dy,
                        rot_deg=rot,
                        inliers=tr.inliers,
                        ecc_refined=tr.ecc_refined,
                        ok=tr.ok,
                    )
                )
            final_tracks[c] = reanchored
        else:
            final_tracks[c] = sliced

    return {
        "action": action,
        "start_frame_idx": start_idx,
        "end_frame_idx": end_idx,
        "kept_cameras": kept_cams,
        "excessive_drift_cameras": excessive_cams,
        "per_cam_raw_max_disp_px": {c: round(v, 3) for c, v in per_cam_max.items()},
        "tracks": final_tracks,
    }


def compute_valid_region_mask(
    tracks: list[FrameTrack],
    width: int,
    height: int,
) -> np.ndarray:
    """Compute uint8 mask (255 = valid in every frame) after warping by tracks."""
    ones = np.full((height, width), 255, dtype=np.uint8)
    valid = np.full((height, width), 255, dtype=np.uint8)
    for tr in tracks:
        if np.allclose(tr.H, np.eye(3), atol=1e-6):
            continue
        warped = cv2.warpPerspective(
            ones, tr.H, (width, height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        valid = cv2.bitwise_and(valid, warped)
    return valid
