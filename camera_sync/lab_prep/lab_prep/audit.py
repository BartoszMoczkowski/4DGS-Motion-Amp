"""Read-only quantitative audit & QA report for synced multi-camera lab captures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .io_utils import discover_capture, make_contact_sheet


def _estimate_orb_shift(
    im0_gray: np.ndarray,
    im1_gray: np.ndarray,
    scale_to_full: float,
) -> tuple[float, float, float, int] | None:
    orb = cv2.ORB_create(2000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    kp0, des0 = orb.detectAndCompute(im0_gray, None)
    kp1, des1 = orb.detectAndCompute(im1_gray, None)
    if des0 is None or des1 is None or len(des0) < 20 or len(des1) < 20:
        return None
    matches = sorted(bf.match(des0, des1), key=lambda m: m.distance)[:400]
    if len(matches) < 12:
        return None
    pts0 = np.float32([kp0[m.queryIdx].pt for m in matches])
    pts1 = np.float32([kp1[m.trainIdx].pt for m in matches])
    M, inl = cv2.estimateAffinePartial2D(pts0, pts1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None or inl is None or int(inl.sum()) < 8:
        return None
    h, w = im0_gray.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    ncx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
    ncy = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
    dx = (ncx - cx) * scale_to_full
    dy = (ncy - cy) * scale_to_full
    rot_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    return float(dx), float(dy), rot_deg, int(inl.sum())


def audit_capture(
    capture_dir: str | Path,
    ref_capture_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    sample_count: int = 16,
    max_shift_warn_px: float = 1.0,
    max_shift_fail_px: float = 15.0,
) -> dict[str, Any]:
    """Run a read-only photometric + geometric diagnostic on a synced capture."""
    info = discover_capture(capture_dir)
    frame_dirs: list[Path] = info["frame_dirs"]
    cameras: list[str] = info["cameras"]
    ext: str = info["ext"]
    w, h = info["width"], info["height"]
    n_frames = info["num_frames"]

    ref_info = discover_capture(ref_capture_dir) if ref_capture_dir else None

    sample_indices = sorted(set(np.linspace(0, n_frames - 1, min(n_frames, sample_count), dtype=int).tolist()))
    work_w = min(1600, w)
    work_h = int(round(h * work_w / w))
    scale_to_full = w / float(work_w)

    f1_images: dict[str, np.ndarray] = {}
    per_cam: dict[str, dict[str, Any]] = {}

    for cam in cameras:
        p0 = frame_dirs[0] / f"{cam}{ext}"
        im0 = cv2.imread(str(p0))
        f1_images[cam] = im0
        im0_gray = cv2.resize(cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY), (work_w, work_h), interpolation=cv2.INTER_AREA)

        lab_samples = []
        hi_pcts = []
        lo_pcts = []
        shifts = []

        for idx in sample_indices:
            p = frame_dirs[idx] / f"{cam}{ext}"
            im = im0 if idx == 0 else cv2.imread(str(p))
            if im is None:
                continue
            small = cv2.resize(im, (800, int(round(h * 800 / w))), interpolation=cv2.INTER_AREA)
            lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab_samples.append(lab.mean(axis=(0, 1)))
            hi_pcts.append(float((small >= 250).any(axis=2).mean() * 100.0))
            lo_pcts.append(float((small <= 5).all(axis=2).mean() * 100.0))

            if idx > 0:
                g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (work_w, work_h), interpolation=cv2.INTER_AREA)
                res = _estimate_orb_shift(im0_gray, g, scale_to_full)
                if res is not None:
                    shifts.append({"frame": idx + 1, "dx": res[0], "dy": res[1], "rot_deg": res[2], "inliers": res[3]})

        lab_arr = np.array(lab_samples, dtype=np.float64)
        disp_arr = np.array([np.hypot(s["dx"], s["dy"]) for s in shifts], dtype=np.float64) if shifts else np.zeros(1)
        rot_arr = np.array([abs(s["rot_deg"]) for s in shifts], dtype=np.float64) if shifts else np.zeros(1)
        max_disp = float(disp_arr.max())

        inter_shift = None
        if ref_info is not None and cam in ref_info["cameras"]:
            ref_p = ref_info["frame_dirs"][0] / f"{cam}{ref_info['ext']}"
            ref_im = cv2.imread(str(ref_p), cv2.IMREAD_GRAYSCALE)
            if ref_im is not None:
                ref_g = cv2.resize(ref_im, (work_w, work_h), interpolation=cv2.INTER_AREA)
                r = _estimate_orb_shift(ref_g, im0_gray, scale_to_full)
                if r is not None:
                    inter_shift = {
                        "dx_px": round(r[0], 3),
                        "dy_px": round(r[1], 3),
                        "dist_px": round(float(np.hypot(r[0], r[1])), 3),
                        "rot_deg": round(r[2], 4),
                    }

        if max_disp > max_shift_fail_px:
            geo_status = "FAIL_EXCESSIVE_DRIFT"
        elif max_disp > max_shift_warn_px:
            geo_status = "WARN_SHAKE_OR_DRIFT"
        else:
            geo_status = "OK"

        per_cam[cam] = {
            "photometric": {
                "mean_L": round(float(lab_arr[:, 0].mean()), 2),
                "mean_a": round(float(lab_arr[:, 1].mean()), 2),
                "mean_b": round(float(lab_arr[:, 2].mean()), 2),
                "drift_L": round(float(lab_arr[:, 0].max() - lab_arr[:, 0].min()), 2),
                "drift_a": round(float(lab_arr[:, 1].max() - lab_arr[:, 1].min()), 2),
                "drift_b": round(float(lab_arr[:, 2].max() - lab_arr[:, 2].min()), 2),
                "clipped_hi_pct": round(float(np.mean(hi_pcts)), 2),
                "clipped_lo_pct": round(float(np.mean(lo_pcts)), 2),
            },
            "geometric": {
                "status": geo_status,
                "max_disp_px": round(max_disp, 3),
                "std_disp_px": round(float(disp_arr.std()), 3),
                "end_dx_px": round(shifts[-1]["dx"], 3) if shifts else 0.0,
                "end_dy_px": round(shifts[-1]["dy"], 3) if shifts else 0.0,
                "max_rot_deg": round(float(rot_arr.max()), 4),
                "inter_capture_shift": inter_shift,
            },
        }

    Ls = [v["photometric"]["mean_L"] for v in per_cam.values()]
    report: dict[str, Any] = {
        "scene": Path(capture_dir).name,
        "capture_dir": str(Path(capture_dir)),
        "ref_capture_dir": str(Path(ref_capture_dir)) if ref_capture_dir else None,
        "num_frames": n_frames,
        "num_cameras": len(cameras),
        "width": w,
        "height": h,
        "fps": info["fps"],
        "summary": {
            "cross_camera_L_spread": round(max(Ls) - min(Ls), 2),
            "max_temporal_L_drift": round(max(v["photometric"]["drift_L"] for v in per_cam.values()), 2),
            "max_intra_disp_px": round(max(v["geometric"]["max_disp_px"] for v in per_cam.values()), 3),
            "cameras_with_excessive_drift": [
                c for c, v in per_cam.items() if v["geometric"]["status"] == "FAIL_EXCESSIVE_DRIFT"
            ],
            "cameras_with_shake": [
                c for c, v in per_cam.items() if v["geometric"]["status"] == "WARN_SHAKE_OR_DRIFT"
            ],
        },
        "cameras": per_cam,
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "qa_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        labels = {
            c: f"{c} L={per_cam[c]['photometric']['mean_L']:.0f} d={per_cam[c]['geometric']['max_disp_px']:.1f}px"
            for c in cameras
        }
        make_contact_sheet(f1_images, out_path / "contact_sheet_raw_f1.jpg", labels=labels)

    return report
