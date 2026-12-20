"""Stage a contiguous temporal window of a cleaned lab-prep multipleview dataset
and triangulate a tight 3D turbine `deform_roi_bbox` via multi-view motion carving.

Non-destructive: reads from a `lab-prep` output directory (e.g. Q:\\6_12_lab_data_clean\\...)
and writes a self-contained `multipleview` scene under `data/multipleview/<name>/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _load_colmap_loader() -> Any:
    repo_root = Path(__file__).resolve().parents[1]
    loader_path = repo_root / "core" / "scene" / "colmap_loader.py"
    spec = importlib.util.spec_from_file_location("colmap_loader", loader_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cam_name_from_extr(extr: Any) -> str:
    # COLMAP image names are `image1.jpg`, `image10.jpg`, ...
    stem = Path(extr.name).stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    return f"cam{int(digits):02d}"


def _extract_K(intr: Any) -> np.ndarray:
    model = str(intr.model).upper()
    p = [float(x) for x in intr.params]
    if model == "PINHOLE":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
    elif model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = p[0]
        cx, cy = p[1], p[2]
    else:
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _compute_2d_motion_mask(
    cam_dir: Path,
    num_frames: int,
    sample_count: int = 32,
    work_width: int = 800,
    p90_thresh: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Compute a clean 2D binary mask of the spinning turbine for one camera."""
    idxs = np.linspace(1, num_frames, min(sample_count, num_frames), dtype=int)
    frames = []
    orig_wh = (0, 0)
    for fi in idxs:
        p = cam_dir / f"frame_{fi:05d}.jpg"
        if not p.exists():
            p = cam_dir / f"frame_{fi:05d}.png"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read {p}")
        h, w = img.shape[:2]
        orig_wh = (w, h)
        scale = work_width / float(w)
        wh = int(round(h * scale))
        gray = cv2.cvtColor(
            cv2.resize(img, (work_width, wh), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        frames.append(gray.astype(np.float32))

    stack = np.stack(frames, axis=0)
    med = np.median(stack, axis=0)
    dev = np.abs(stack - med[None, :, :])
    p90 = np.percentile(dev, 90, axis=0)

    # Adaptive floor: ensure threshold is above background sensor/deband noise
    bg_noise = float(np.percentile(p90, 50))
    eff_thresh = max(p90_thresh, bg_noise * 3.5)
    raw_mask = (p90 >= eff_thresh).astype(np.uint8)

    # Morphological cleanup: open to remove isolated noise, close to fill blade gaps
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    clean = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, k_open)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_close)

    # Keep only significant connected components (>= 15% of largest component)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    if n_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        keep = np.zeros_like(clean)
        for lbl_idx in range(1, n_labels):
            if stats[lbl_idx, cv2.CC_STAT_AREA] >= max(50, int(0.15 * max_area)):
                keep[labels == lbl_idx] = 1
        clean = keep

    # Slight dilation so blade tips are never clipped
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    clean = cv2.dilate(clean, k_dil, iterations=1)

    # Also read frame 1 BGR at work_width for verification overlay
    f1 = cv2.imread(str(cam_dir / "frame_00001.jpg"), cv2.IMREAD_COLOR)
    f1_small = cv2.resize(f1, (clean.shape[1], clean.shape[0]), interpolation=cv2.INTER_AREA)
    return clean, f1_small, orig_wh


def _triangulate_centroid(
    cams: list[dict[str, Any]],
) -> np.ndarray:
    """Least-squares 3D intersection of rays through each camera's 2D motion mask centroid."""
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for c in cams:
        ys, xs = np.nonzero(c["mask"])
        if len(xs) == 0:
            continue
        sx = c["orig_w"] / float(c["mask"].shape[1])
        sy = c["orig_h"] / float(c["mask"].shape[0])
        u = float(xs.mean()) * sx
        v = float(ys.mean()) * sy
        K_inv = np.linalg.inv(c["K"])
        d_cam = K_inv @ np.array([u, v, 1.0])
        d_world = c["R"].T @ d_cam
        d_world /= np.linalg.norm(d_world)
        C = c["C"]
        P = np.eye(3) - np.outer(d_world, d_world)
        A += P
        b += P @ C
    return np.linalg.solve(A, b)


def _carve_3d_roi(
    cams: list[dict[str, Any]],
    center: np.ndarray,
    half_extent: float,
    grid_n: int,
    min_views: int,
) -> np.ndarray:
    """Return (M, 3) world coordinates of voxels seen inside >= min_views 2D masks."""
    xs = np.linspace(center[0] - half_extent, center[0] + half_extent, grid_n)
    ys = np.linspace(center[1] - half_extent, center[1] + half_extent, grid_n)
    zs = np.linspace(center[2] - half_extent, center[2] + half_extent, grid_n)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (N, 3)

    votes = np.zeros(len(pts), dtype=np.int32)
    for c in cams:
        mask = c["mask"]
        mh, mw = mask.shape
        sx = mw / float(c["orig_w"])
        sy = mh / float(c["orig_h"])
        # World -> camera: X_c = R @ X_w + t
        Xc = (pts @ c["R"].T) + c["t"][None, :]
        z = Xc[:, 2]
        valid = z > 0.1
        u = np.round((c["K"][0, 0] * (Xc[:, 0] / np.where(valid, z, 1.0)) + c["K"][0, 2]) * sx).astype(np.int32)
        v = np.round((c["K"][1, 1] * (Xc[:, 1] / np.where(valid, z, 1.0)) + c["K"][1, 2]) * sy).astype(np.int32)
        in_bounds = valid & (u >= 0) & (u < mw) & (v >= 0) & (v < mh)
        idx = np.nonzero(in_bounds)[0]
        hits = mask[v[idx], u[idx]] > 0
        votes[idx[hits]] += 1

    return pts[votes >= min_views]


def _draw_bbox_wireframe(
    img: np.ndarray,
    bbox: list[float],
    cam: dict[str, Any],
    color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    out = img.copy()
    xmin, ymin, zmin, xmax, ymax, zmax = bbox
    corners = np.array(
        [
            [xmin, ymin, zmin],
            [xmax, ymin, zmin],
            [xmax, ymax, zmin],
            [xmin, ymax, zmin],
            [xmin, ymin, zmax],
            [xmax, ymin, zmax],
            [xmax, ymax, zmax],
            [xmin, ymax, zmax],
        ],
        dtype=np.float64,
    )
    mh, mw = cam["mask"].shape
    sx = mw / float(cam["orig_w"])
    sy = mh / float(cam["orig_h"])
    Xc = (corners @ cam["R"].T) + cam["t"][None, :]
    pts2d = []
    for x, y, z in Xc:
        u = int(round((cam["K"][0, 0] * (x / z) + cam["K"][0, 2]) * sx))
        v = int(round((cam["K"][1, 1] * (y / z) + cam["K"][1, 2]) * sy))
        pts2d.append((u, v))

    # Draw 2D motion mask contour in cyan
    contours, _ = cv2.findContours(cam["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 0), 2)

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for i, j in edges:
        cv2.line(out, pts2d[i], pts2d[j], color, 2, cv2.LINE_AA)

    cv2.putText(
        out,
        cam["name"],
        (14, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Source lab-prep multipleview dir")
    ap.add_argument("--dst", required=True, help="Destination multipleview dir inside repo")
    ap.add_argument("--start", type=int, default=0, help="0-based start frame index")
    ap.add_argument("--frames", type=int, default=96, help="Number of contiguous frames to stage")
    ap.add_argument("--pad-frac", type=float, default=0.20, help="Fractional padding around carved 3D ROI bbox")
    ap.add_argument("--min-views", type=int, default=0, help="Min camera views for voxel carving (0 = N-1)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel file copy workers")
    ap.add_argument("--force", action="store_true", help="Overwrite existing destination")
    args = ap.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    if dst.exists():
        if not args.force:
            raise FileExistsError(f"Destination {dst} already exists (pass --force to overwrite)")
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    # 1. Load COLMAP sparse model to get registered cameras
    cl = _load_colmap_loader()
    sparse_src = src / "sparse_"
    extrs = cl.read_extrinsics_binary(str(sparse_src / "images.bin"))
    intrs = cl.read_intrinsics_binary(str(sparse_src / "cameras.bin"))

    reg_cams = sorted(
        [( _cam_name_from_extr(e), e ) for e in extrs.values()],
        key=lambda x: x[0],
    )
    print(f"[stage] Registered COLMAP cameras ({len(reg_cams)}): {[c for c, _ in reg_cams]}")

    # 2. Copy static COLMAP + point cloud artifacts
    shutil.copytree(sparse_src, dst / "sparse_")
    for fname in ("points3D_multipleview.ply", "poses_bounds_multipleview.npy"):
        p = src / fname
        if p.exists():
            shutil.copy2(p, dst / fname)

    # 3. Copy frame window for registered cameras (renumbered 1..frames)
    copy_jobs: list[tuple[Path, Path]] = []
    for cam_name, _ in reg_cams:
        cam_src = src / cam_name
        cam_dst = dst / cam_name
        cam_dst.mkdir(parents=True, exist_ok=True)
        for out_i in range(args.frames):
            src_num = args.start + out_i + 1
            dst_num = out_i + 1
            sp = cam_src / f"frame_{src_num:05d}.jpg"
            ext = ".jpg"
            if not sp.exists():
                sp = cam_src / f"frame_{src_num:05d}.png"
                ext = ".png"
            if not sp.exists():
                raise FileNotFoundError(f"Missing source frame: {sp}")
            dp = cam_dst / f"frame_{dst_num:05d}{ext}"
            copy_jobs.append((sp, dp))

    print(f"[stage] Copying {len(copy_jobs)} frames ({len(reg_cams)} cams x {args.frames} frames)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(lambda pair: shutil.copy2(pair[0], pair[1]), copy_jobs))

    # 4. Slice offsets.json cleanly
    offsets_src = src / "offsets.json"
    if offsets_src.exists():
        off = json.loads(offsets_src.read_text(encoding="utf-8"))
        fps = float(off.get("fps", 20.0))
        dt_start = args.start / fps
        if args.start > 0:
            drifts = off.get("drift_s_per_s", {})
            for cname in list(off.get("offsets_s", {}).keys()):
                off["offsets_s"][cname] = float(off["offsets_s"][cname]) + float(drifts.get(cname, 0.0)) * dt_start
        if "frame_times_s" in off and isinstance(off["frame_times_s"], dict):
            ref_cam = off.get("reference_camera", "cam01")
            t0 = float(off["frame_times_s"][ref_cam][args.start])
            for cname, vals in off["frame_times_s"].items():
                sliced = vals[args.start : args.start + args.frames]
                off["frame_times_s"][cname] = [float(v) - t0 for v in sliced]
        off["frame_count"] = args.frames
        off["duration_s"] = (args.frames - 1) / fps
        off.setdefault("provenance", {})["staged_window"] = {
            "source_dir": str(src),
            "start_frame_idx": args.start,
            "num_frames": args.frames,
        }
        (dst / "offsets.json").write_text(json.dumps(off, indent=2), encoding="utf-8")
        print(f"[stage] Wrote sliced offsets.json (frame_count={args.frames}, fps={fps:.4f})")

    # 5. Compute 2D motion masks & triangulate 3D ROI bbox
    print("[stage] Computing 2D temporal-deviation masks and carving 3D turbine ROI...")
    cams_info = []
    for cam_name, extr in reg_cams:
        mask, f1_small, (ow, oh) = _compute_2d_motion_mask(dst / cam_name, args.frames)
        R = cl.qvec2rotmat(extr.qvec)
        t = np.array(extr.tvec, dtype=np.float64)
        C = -R.T @ t
        K = _extract_K(intrs[extr.camera_id])
        cov = 100.0 * float(mask.mean())
        print(f"  {cam_name}: motion mask covers {cov:.2f}% of frame")
        cams_info.append(
            {
                "name": cam_name,
                "R": R,
                "t": t,
                "C": C,
                "K": K,
                "orig_w": ow,
                "orig_h": oh,
                "mask": mask,
                "f1_small": f1_small,
            }
        )

    centroid = _triangulate_centroid(cams_info)
    print(f"[stage] Triangulated turbine centroid: {np.round(centroid, 3)}")

    min_views = args.min_views if args.min_views > 0 else max(4, len(cams_info) - 1)
    # Coarse carve (±6.0 world units around centroid)
    voxels_coarse = _carve_3d_roi(cams_info, centroid, half_extent=6.0, grid_n=96, min_views=min_views)
    if len(voxels_coarse) == 0:
        min_views = max(4, len(cams_info) - 2)
        print(f"[stage] Retrying coarse carve with min_views={min_views}...")
        voxels_coarse = _carve_3d_roi(cams_info, centroid, half_extent=8.0, grid_n=96, min_views=min_views)
    if len(voxels_coarse) == 0:
        raise RuntimeError("3D ROI voxel carving found 0 occupied voxels")

    c_min = voxels_coarse.min(axis=0)
    c_max = voxels_coarse.max(axis=0)
    c_mid = 0.5 * (c_min + c_max)
    c_half = float(0.65 * np.max(c_max - c_min))
    # Fine carve around coarse bounds
    voxels_fine = _carve_3d_roi(cams_info, c_mid, half_extent=max(c_half, 1.0), grid_n=96, min_views=min_views)
    pts_use = voxels_fine if len(voxels_fine) >= 20 else voxels_coarse

    lo = np.percentile(pts_use, 1, axis=0)
    hi = np.percentile(pts_use, 99, axis=0)
    span = hi - lo
    pad = span * args.pad_frac
    bbox = [round(float(x), 3) for x in np.concatenate([lo - pad, hi + pad])]
    print(f"[stage] Carved {len(pts_use)} voxels (min_views={min_views}/{len(cams_info)})")
    print(f"[stage] Raw bounds: lo={np.round(lo, 3)}, hi={np.round(hi, 3)}")
    print(f"[stage] Padded deform_roi_bbox (+{int(args.pad_frac*100)}%): {bbox}")

    roi_meta = {
        "centroid": [round(float(x), 4) for x in centroid],
        "raw_min": [round(float(x), 4) for x in lo],
        "raw_max": [round(float(x), 4) for x in hi],
        "pad_frac": args.pad_frac,
        "min_views": min_views,
        "n_registered_views": len(cams_info),
        "n_carved_voxels": int(len(pts_use)),
        "deform_roi_bbox": bbox,
    }
    (dst / "roi_bbox.json").write_text(json.dumps(roi_meta, indent=2), encoding="utf-8")

    # 6. Render 8-camera verification contact sheet
    tiles = [_draw_bbox_wireframe(c["f1_small"], bbox, c) for c in cams_info]
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    th, tw = tiles[0].shape[:2]
    grid = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, t_img in enumerate(tiles):
        r, col = divmod(idx, cols)
        grid[r * th : (r + 1) * th, col * tw : (col + 1) * tw] = t_img
    out_vis = dst / "roi_bbox_verification.jpg"
    cv2.imwrite(str(out_vis), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[stage] Saved ROI verification contact sheet: {out_vis}")


if __name__ == "__main__":
    main()
