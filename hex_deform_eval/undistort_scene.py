"""Undistort a COLMAP MultipleView scene into an exact PINHOLE scene."""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np


CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
}


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = [float(v) for v in qvec]
    return np.array(
        [
            [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
            [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
            [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
        ],
        dtype=np.float64,
    )


def read_cameras_bin(path: Path) -> dict[int, dict]:
    cams: dict[int, dict] = {}
    with path.open("rb") as f:
        num = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num):
            cid, mid, w, h = struct.unpack("<iiQQ", f.read(24))
            mname, nparams = CAMERA_MODELS[mid]
            params = list(struct.unpack(f"<{nparams}d", f.read(8 * nparams)))
            cams[cid] = {
                "id": cid,
                "model_id": mid,
                "model": mname,
                "width": int(w),
                "height": int(h),
                "params": params,
            }
    return cams


def write_cameras_bin(path: Path, cams: dict[int, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for cid in sorted(cams):
            cam = cams[cid]
            params = [float(v) for v in cam["params"]]
            f.write(struct.pack("<iiQQ", int(cam["id"]), int(cam["model_id"]), int(cam["width"]), int(cam["height"])))
            f.write(struct.pack(f"<{len(params)}d", *params))


def read_images_bin(path: Path) -> list[dict]:
    images: list[dict] = []
    with path.open("rb") as f:
        num = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num):
            iid = struct.unpack("<i", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            cid = struct.unpack("<i", f.read(4))[0]
            name_bytes = bytearray()
            while (ch := f.read(1)) != b"\x00":
                name_bytes.extend(ch)
            n2d = struct.unpack("<Q", f.read(8))[0]
            xys = np.empty((n2d, 2), dtype=np.float64)
            pids = np.empty(n2d, dtype=np.int64)
            for idx in range(n2d):
                u, v, pid = struct.unpack("<ddq", f.read(24))
                xys[idx, 0] = u
                xys[idx, 1] = v
                pids[idx] = pid
            images.append(
                {
                    "id": int(iid),
                    "qvec": qvec,
                    "tvec": tvec,
                    "camera_id": int(cid),
                    "name": name_bytes.decode("utf-8"),
                    "xys": xys,
                    "point3D_ids": pids,
                }
            )
    return images


def write_images_bin(path: Path, images: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for img in images:
            f.write(struct.pack("<i", int(img["id"])))
            f.write(struct.pack("<4d", *[float(v) for v in img["qvec"]]))
            f.write(struct.pack("<3d", *[float(v) for v in img["tvec"]]))
            f.write(struct.pack("<i", int(img["camera_id"])))
            f.write(img["name"].encode("utf-8") + b"\x00")
            xys = img["xys"]
            pids = img["point3D_ids"]
            f.write(struct.pack("<Q", len(xys)))
            for idx in range(len(xys)):
                f.write(struct.pack("<ddq", float(xys[idx, 0]), float(xys[idx, 1]), int(pids[idx])))


def read_points3d_bin(path: Path) -> dict[int, np.ndarray]:
    pts: dict[int, np.ndarray] = {}
    with path.open("rb") as f:
        num = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num):
            pid = struct.unpack("<Q", f.read(8))[0]
            xyz = struct.unpack("<3d", f.read(24))
            f.read(3 + 8)
            tlen = struct.unpack("<Q", f.read(8))[0]
            f.read(tlen * 8)
            pts[int(pid)] = np.array(xyz, dtype=np.float64)
    return pts


def camera_matrix_and_dist(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    model = cam["model"]
    p = cam["params"]
    if model == "SIMPLE_PINHOLE":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        dist = np.zeros(4, dtype=np.float64)
    elif model == "PINHOLE":
        fx, fy, cx, cy = p[:4]
        dist = np.zeros(4, dtype=np.float64)
    elif model == "SIMPLE_RADIAL":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        dist = np.array([p[3], 0.0, 0.0, 0.0], dtype=np.float64)
    elif model == "RADIAL":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        dist = np.array([p[3], p[4], 0.0, 0.0], dtype=np.float64)
    elif model == "OPENCV":
        fx, fy, cx, cy = p[:4]
        dist = np.array(p[4:8], dtype=np.float64)
    elif model == "FULL_OPENCV":
        fx, fy, cx, cy = p[:4]
        dist = np.array(p[4:12], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported COLMAP camera model for undistortion: {model}")
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return k_mat, dist


def compute_reprojection_errors(
    cams: dict[int, dict], images: list[dict], pts3d: dict[int, np.ndarray]
) -> dict:
    pinhole_errs: list[float] = []
    model_errs: list[float] = []
    for img in images:
        cam = cams[img["camera_id"]]
        k_mat, dist = camera_matrix_and_dist(cam)
        fx, fy, cx, cy = k_mat[0, 0], k_mat[1, 1], k_mat[0, 2], k_mat[1, 2]
        rot = qvec2rotmat(img["qvec"])
        tvec = img["tvec"]
        for (u, v), pid in zip(img["xys"], img["point3D_ids"]):
            if pid == -1 or int(pid) not in pts3d:
                continue
            pc = rot @ pts3d[int(pid)] + tvec
            if pc[2] <= 0:
                continue
            xn, yn = pc[0] / pc[2], pc[1] / pc[2]
            up, vp = fx * xn + cx, fy * yn + cy
            pinhole_errs.append(float(np.hypot(up - u, vp - v)))
            r2 = xn * xn + yn * yn
            r4 = r2 * r2
            r6 = r4 * r2
            k1 = dist[0] if len(dist) > 0 else 0.0
            k2 = dist[1] if len(dist) > 1 else 0.0
            p1 = dist[2] if len(dist) > 2 else 0.0
            p2 = dist[3] if len(dist) > 3 else 0.0
            k3 = dist[4] if len(dist) > 4 else 0.0
            radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
            xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
            yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
            um, vm = fx * xd + cx, fy * yd + cy
            model_errs.append(float(np.hypot(um - u, vm - v)))
    if not pinhole_errs:
        return {"count": 0}
    pe = np.asarray(pinhole_errs, dtype=np.float64)
    me = np.asarray(model_errs, dtype=np.float64)
    return {
        "count": int(len(pe)),
        "pinhole_p50": float(np.percentile(pe, 50)),
        "pinhole_p90": float(np.percentile(pe, 90)),
        "pinhole_p99": float(np.percentile(pe, 99)),
        "pinhole_max": float(np.max(pe)),
        "model_p50": float(np.percentile(me, 50)),
        "model_p90": float(np.percentile(me, 90)),
    }


def _extract_cam_name(image_name: str) -> str:
    stem = Path(image_name).stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    if not digits:
        raise ValueError(f"Could not extract camera index from image name {image_name!r}")
    return f"cam{int(digits):02d}"


def _undistort_camera_frames(
    scene_dir: Path,
    output_dir: Path,
    cam_name: str,
    k_mat: np.ndarray,
    dist: np.ndarray,
    width: int,
    height: int,
    jpeg_quality: int,
    save_preview: bool,
) -> dict:
    src_cam = scene_dir / cam_name
    dst_cam = output_dir / cam_name
    dst_cam.mkdir(parents=True, exist_ok=True)
    frames = sorted(src_cam.glob("frame_*.jpg"))
    if not frames:
        frames = sorted(src_cam.glob("frame_*.png"))
    if not frames:
        raise FileNotFoundError(f"No frames found in {src_cam}")

    map1, map2 = cv2.initUndistortRectifyMap(
        k_mat, dist, None, k_mat, (width, height), cv2.CV_32FC1
    )
    oob = (map1 < 0.0) | (map1 > float(width - 1)) | (map2 < 0.0) | (map2 > float(height - 1))
    oob_fraction = float(oob.mean())

    for idx, src_path in enumerate(frames):
        raw = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if raw is None:
            raise RuntimeError(f"Failed to read {src_path}")
        if raw.shape[1] != width or raw.shape[0] != height:
            raise ValueError(
                f"Shape mismatch for {src_path}: got {raw.shape[1]}x{raw.shape[0]}, expected {width}x{height}"
            )
        undistorted = cv2.remap(
            raw, map1, map2, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT
        )
        dst_path = dst_cam / src_path.name
        if dst_path.suffix.lower() in {".jpg", ".jpeg"}:
            ok = cv2.imwrite(str(dst_path), undistorted, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        else:
            ok = cv2.imwrite(str(dst_path), undistorted, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError(f"Failed to write {dst_path}")
        if save_preview and idx == 0:
            prev_dir = output_dir / "previews"
            prev_dir.mkdir(parents=True, exist_ok=True)
            left = cv2.resize(raw, (1280, 720))
            right = cv2.resize(undistorted, (1280, 720))
            cv2.putText(left, f"{cam_name} raw ({raw.shape[1]}x{raw.shape[0]})", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.putText(right, f"{cam_name} undistorted PINHOLE", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imwrite(str(prev_dir / f"{cam_name}_undistort.jpg"), np.hstack([left, right]), [cv2.IMWRITE_JPEG_QUALITY, 94])

    return {
        "camera": cam_name,
        "frames": len(frames),
        "out_of_bounds_fraction": oob_fraction,
    }


def undistort_scene(
    scene_dir: Path,
    output_dir: Path,
    workers: int = 4,
    jpeg_quality: int = 98,
    overwrite: bool = False,
) -> dict:
    if output_dir.exists():
        if any(output_dir.iterdir()):
            if not overwrite:
                raise FileExistsError(f"Refusing to overwrite non-empty output: {output_dir}")
            shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sparse_in = scene_dir / "sparse_"
    cams = read_cameras_bin(sparse_in / "cameras.bin")
    images = read_images_bin(sparse_in / "images.bin")
    pts3d = read_points3d_bin(sparse_in / "points3D.bin")

    before_err = compute_reprojection_errors(cams, images, pts3d)

    # Convert COLMAP cameras to PINHOLE and undistort sparse_ 2D keypoints
    pinhole_cams: dict[int, dict] = {}
    k_by_cid: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for cid, cam in cams.items():
        k_mat, dist = camera_matrix_and_dist(cam)
        k_by_cid[cid] = (k_mat, dist)
        pinhole_cams[cid] = {
            "id": cid,
            "model_id": 1,
            "model": "PINHOLE",
            "width": cam["width"],
            "height": cam["height"],
            "params": [
                float(k_mat[0, 0]),
                float(k_mat[1, 1]),
                float(k_mat[0, 2]),
                float(k_mat[1, 2]),
            ],
        }

    undist_images: list[dict] = []
    for img in images:
        new_img = dict(img)
        if len(img["xys"]) > 0:
            k_mat, dist = k_by_cid[img["camera_id"]]
            pts_u = cv2.undistortPoints(
                img["xys"].reshape(-1, 1, 2), k_mat, dist, P=k_mat
            ).reshape(-1, 2)
            new_img["xys"] = pts_u
        undist_images.append(new_img)

    after_err = compute_reprojection_errors(pinhole_cams, undist_images, pts3d)

    sparse_out = output_dir / "sparse_"
    sparse_out.mkdir(parents=True, exist_ok=True)
    write_cameras_bin(sparse_out / "cameras.bin", pinhole_cams)
    write_images_bin(sparse_out / "images.bin", undist_images)
    shutil.copy2(sparse_in / "points3D.bin", sparse_out / "points3D.bin")

    # Copy top-level metadata files
    for item in scene_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, output_dir / item.name)

    # Undistort all camera frames
    cam_jobs = []
    for img in images:
        cam_name = _extract_cam_name(img["name"])
        cam = cams[img["camera_id"]]
        k_mat, dist = k_by_cid[img["camera_id"]]
        cam_jobs.append((cam_name, k_mat, dist, cam["width"], cam["height"]))
    cam_jobs.sort(key=lambda x: x[0])

    cam_reports = []
    preview_cams = {"cam01", "cam05", "cam09"}
    if workers > 1 and len(cam_jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _undistort_camera_frames,
                    scene_dir,
                    output_dir,
                    cam_name,
                    k_mat,
                    dist,
                    width,
                    height,
                    jpeg_quality,
                    cam_name in preview_cams,
                ): cam_name
                for cam_name, k_mat, dist, width, height in cam_jobs
            }
            for fut in as_completed(futures):
                cam_reports.append(fut.result())
    else:
        for cam_name, k_mat, dist, width, height in cam_jobs:
            cam_reports.append(
                _undistort_camera_frames(
                    scene_dir,
                    output_dir,
                    cam_name,
                    k_mat,
                    dist,
                    width,
                    height,
                    jpeg_quality,
                    cam_name in preview_cams,
                )
            )
    cam_reports.sort(key=lambda r: r["camera"])

    report = {
        "source_scene": str(scene_dir.resolve()),
        "output_scene": str(output_dir.resolve()),
        "jpeg_quality": jpeg_quality,
        "input_cameras": list(cams.values()),
        "output_cameras": list(pinhole_cams.values()),
        "reprojection_before": before_err,
        "reprojection_after": after_err,
        "max_out_of_bounds_fraction": max((r["out_of_bounds_fraction"] for r in cam_reports), default=0.0),
        "cameras": cam_reports,
    }
    (output_dir / "undistort_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--jpeg-quality", type=int, default=98)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    report = undistort_scene(
        args.scene,
        args.out,
        workers=args.workers,
        jpeg_quality=args.jpeg_quality,
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "reprojection_before": report["reprojection_before"],
        "reprojection_after": report["reprojection_after"],
        "max_out_of_bounds_fraction": report["max_out_of_bounds_fraction"],
    }, indent=2))


if __name__ == "__main__":
    main()
