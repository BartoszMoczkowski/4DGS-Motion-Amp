"""Versioned, immutable static background asset manager (pure Python, Layer-1 safe).

Stores reusable 3DGS static background packages under ``assets/backgrounds/<bg_id>/``
(overridable via ``PIPELINE_BACKGROUNDS_ROOT`` for tests):

    assets/backgrounds/<bg_id>/
        background.ply       # Converged static 3DGS Gaussian set G_B
        sparse_/             # Master rig calibration (cameras.bin, images.bin, ...)
        manifest.json        # Immutable metadata, SHA-256 digests, ROI bounds, metrics

No heavy imports (torch/docker/numpy) at module scope so this module stays fast and
importable in CPU-only sandbox tests.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import re
import shutil
import struct
from pathlib import Path
from typing import Any, Optional, Sequence

from .. import paths as pipeline_paths

_BG_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_BACKGROUNDS_ROOT_ENV = "PIPELINE_BACKGROUNDS_ROOT"


def get_backgrounds_root() -> Path:
    """Return host path to the versioned background assets root directory."""
    override = os.environ.get(_BACKGROUNDS_ROOT_ENV)
    if override:
        return Path(override).resolve()
    return pipeline_paths.get_roots().repo_root_host / "assets" / "backgrounds"


def validate_bg_id(bg_id: str) -> str:
    """Validate a background asset ID (blocks path traversal and illegal characters)."""
    if not isinstance(bg_id, str) or not _BG_ID_RE.match(bg_id):
        raise ValueError(
            f"Invalid background asset ID {bg_id!r}: must match {_BG_ID_RE.pattern} "
            "(alphanumeric start, up to 64 chars of [A-Za-z0-9._-])"
        )
    if ".." in bg_id:
        raise ValueError(f"Invalid background asset ID {bg_id!r}: '..' is forbidden")
    return bg_id


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_directory(directory: Path) -> Optional[str]:
    if not directory.is_dir():
        return None
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    if not files:
        return None
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(directory).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(sha256_file(p).encode("utf-8"))
    return h.hexdigest()


def resolve_background_asset_dir(asset_ref: str | Path) -> Path:
    """Resolve either a short ``bg_id`` or an explicit host path to a background asset dir."""
    raw = str(asset_ref).strip()
    if not raw:
        raise ValueError("Empty background_asset reference")
    candidate = Path(raw)
    if candidate.is_dir() or candidate.is_file():
        return candidate.resolve()
    # Treat as a short bg_id under assets/backgrounds/<bg_id>
    validate_bg_id(raw)
    bg_dir = get_backgrounds_root() / raw
    return bg_dir.resolve()


def _count_ply_vertices(ply_path: Path) -> Optional[int]:
    """Read ``element vertex N`` from a PLY header without requiring plyfile/numpy."""
    try:
        with open(ply_path, "rb") as f:
            for _ in range(64):
                line = f.readline()
                if not line:
                    break
                text = line.decode("ascii", errors="ignore").strip()
                if text.startswith("element vertex "):
                    return int(text.split()[2])
                if text == "end_header":
                    break
    except Exception:
        return None
    return None


def package_background_asset(
    bg_id: str,
    trained_ply: str | Path,
    source_scene_dir: Optional[str | Path] = None,
    roi_bbox: Optional[Sequence[float]] = None,
    eval_metrics: Optional[dict[str, Any]] = None,
    config_snapshot: Optional[dict[str, Any]] = None,
    force: bool = False,
) -> dict[str, Any]:
    """Create an immutable versioned background asset package under ``assets/backgrounds/<bg_id>/``."""
    validate_bg_id(bg_id)
    ply_src = Path(trained_ply).resolve()
    if not ply_src.is_file():
        raise FileNotFoundError(f"Trained background PLY not found: {ply_src}")

    bg_dir = get_backgrounds_root() / bg_id
    if bg_dir.exists():
        if not force:
            raise FileExistsError(
                f"Background asset {bg_id!r} already exists at {bg_dir}. "
                "Background assets are immutable — use a new version ID or pass force=True."
            )
        shutil.rmtree(bg_dir)
    bg_dir.mkdir(parents=True, exist_ok=True)

    ply_dst = bg_dir / "background.ply"
    shutil.copy2(ply_src, ply_dst)
    ply_sha = sha256_file(ply_dst)

    sparse_sha = None
    source_str = None
    if source_scene_dir is not None:
        src_path = Path(source_scene_dir).resolve()
        source_str = str(src_path)
        sparse_src = src_path / "sparse_"
        if sparse_src.is_dir():
            shutil.copytree(sparse_src, bg_dir / "sparse_")
            sparse_sha = _hash_directory(bg_dir / "sparse_")
        roi_npz = src_path / "roi_voxels.npz"
        if roi_npz.is_file():
            shutil.copy2(roi_npz, bg_dir / "roi_voxels.npz")

    roi_list = None
    if roi_bbox is not None:
        roi_list = [float(v) for v in roi_bbox]
        if len(roi_list) != 6:
            raise ValueError(f"roi_bbox must have 6 floats, got {roi_bbox!r}")
        (bg_dir / "roi_bbox.json").write_text(
            json.dumps({"roi_bbox": roi_list}, indent=2), encoding="utf-8"
        )

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "bg_id": bg_id,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "background_ply": "background.ply",
        "ply_sha256": ply_sha,
        "ply_bytes": ply_dst.stat().st_size,
        "n_gaussians": _count_ply_vertices(ply_dst),
        "sparse_sha256": sparse_sha,
        "source_scene": source_str,
        "roi_bbox": roi_list,
        "static_eval_metrics": eval_metrics or {},
        "config_snapshot": config_snapshot or {},
        "mutable_fields": [],
    }
    (bg_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def load_background_manifest(bg_id_or_dir: str | Path) -> dict[str, Any]:
    bg_dir = resolve_background_asset_dir(bg_id_or_dir)
    manifest_path = bg_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Background manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["_asset_dir"] = str(bg_dir)
    return data


def list_background_assets() -> list[dict[str, Any]]:
    root = get_backgrounds_root()
    if not root.is_dir():
        return []
    results = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "manifest.json").is_file():
            try:
                results.append(load_background_manifest(child))
            except Exception:
                continue
    return results


def verify_background_integrity(bg_id_or_dir: str | Path) -> dict[str, Any]:
    """Verify ``background.ply`` (and ``sparse_/`` if hashed) against ``manifest.json``."""
    bg_dir = resolve_background_asset_dir(bg_id_or_dir)
    manifest = load_background_manifest(bg_dir)
    ply_path = bg_dir / manifest.get("background_ply", "background.ply")
    if not ply_path.is_file():
        raise FileNotFoundError(f"Missing background PLY: {ply_path}")
    actual_sha = sha256_file(ply_path)
    expected_sha = manifest.get("ply_sha256")
    ply_ok = (expected_sha is None) or (actual_sha == expected_sha)

    sparse_expected = manifest.get("sparse_sha256")
    sparse_actual = _hash_directory(bg_dir / "sparse_")
    sparse_ok = (sparse_expected is None) or (sparse_actual == sparse_expected)

    if not ply_ok:
        raise ValueError(
            f"Background asset {manifest.get('bg_id')!r} PLY integrity failed: "
            f"expected {expected_sha}, got {actual_sha}"
        )
    if not sparse_ok:
        raise ValueError(
            f"Background asset {manifest.get('bg_id')!r} sparse_/ integrity failed: "
            f"expected {sparse_expected}, got {sparse_actual}"
        )
    return {
        "bg_id": manifest.get("bg_id"),
        "asset_dir": str(bg_dir),
        "ply_ok": ply_ok,
        "sparse_ok": sparse_ok,
        "ply_sha256": actual_sha,
    }


# --- Pure-Python COLMAP binary calibration comparator (host-safe, no numpy/torch) ---

_COLMAP_MODEL_NUM_PARAMS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def _read_cameras_bin_pure(path: Path) -> dict[int, dict[str, Any]]:
    cams: dict[int, dict[str, Any]] = {}
    with open(path, "rb") as f:
        (num_cams,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_cams):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            model_name, num_params = _COLMAP_MODEL_NUM_PARAMS[model_id]
            params = struct.unpack(f"<{num_params}d", f.read(8 * num_params))
            cams[cam_id] = {
                "id": cam_id,
                "model": model_name,
                "width": width,
                "height": height,
                "params": list(params),
            }
    return cams


def _read_images_bin_pure(path: Path) -> dict[str, dict[str, Any]]:
    imgs: dict[str, dict[str, Any]] = {}
    with open(path, "rb") as f:
        (num_imgs,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_imgs):
            img_id, qw, qx, qy, qz, tx, ty, tz, cam_id = struct.unpack("<idddddddi", f.read(64))
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if not ch or ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = os.path.basename(name_bytes.decode("utf-8", errors="replace"))
            (num_pts2d,) = struct.unpack("<Q", f.read(8))
            f.seek(num_pts2d * 24, os.SEEK_CUR)
            imgs[name] = {
                "id": img_id,
                "qvec": (qw, qx, qy, qz),
                "tvec": (tx, ty, tz),
                "camera_id": cam_id,
                "name": name,
            }
    return imgs


def _qvec_to_rotmat_pure(q: tuple[float, float, float, float]) -> list[list[float]]:
    w, x, y, z = q
    return [
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ]


def _cam_center_pure(R: list[list[float]], t: tuple[float, float, float]) -> tuple[float, float, float]:
    # C = -R^T @ t
    return (
        -(R[0][0] * t[0] + R[1][0] * t[1] + R[2][0] * t[2]),
        -(R[0][1] * t[0] + R[1][1] * t[1] + R[2][1] * t[2]),
        -(R[0][2] * t[0] + R[1][2] * t[1] + R[2][2] * t[2]),
    )


def compare_colmap_sparse_pure(
    bg_sparse_dir: str | Path,
    dyn_sparse_dir: str | Path,
) -> dict[str, Any]:
    """Compare COLMAP ``cameras.bin`` & ``images.bin`` on the host without numpy/torch."""
    bg_sparse = Path(bg_sparse_dir)
    dyn_sparse = Path(dyn_sparse_dir)
    bg_int = _read_cameras_bin_pure(bg_sparse / "cameras.bin")
    bg_ext = _read_images_bin_pure(bg_sparse / "images.bin")
    dyn_int = _read_cameras_bin_pure(dyn_sparse / "cameras.bin")
    dyn_ext = _read_images_bin_pure(dyn_sparse / "images.bin")

    missing_in_dyn = sorted(set(bg_ext) - set(dyn_ext))
    extra_in_dyn = sorted(set(dyn_ext) - set(bg_ext))
    common = sorted(set(bg_ext) & set(dyn_ext))

    max_trans_mm = 0.0
    max_rot_deg = 0.0
    max_intr_diff = 0.0
    per_camera: dict[str, Any] = {}

    for name in common:
        b = bg_ext[name]
        d = dyn_ext[name]
        Rb = _qvec_to_rotmat_pure(b["qvec"])
        Rd = _qvec_to_rotmat_pure(d["qvec"])
        cb = _cam_center_pure(Rb, b["tvec"])
        cd = _cam_center_pure(Rd, d["tvec"])
        trans_mm = math.sqrt(sum((cd[i] - cb[i]) ** 2 for i in range(3))) * 1000.0
        # trace(Rb^T @ Rd) = sum_{i,j} Rb[i][j] * Rd[i][j]
        tr = sum(Rb[i][j] * Rd[i][j] for i in range(3) for j in range(3))
        cos_theta = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
        rot_deg = math.degrees(math.acos(cos_theta))

        b_cam = bg_int.get(b["camera_id"])
        d_cam = dyn_int.get(d["camera_id"])
        intr_diff = 0.0
        intr_model_match = True
        if b_cam is not None and d_cam is not None:
            intr_model_match = (
                b_cam["model"] == d_cam["model"]
                and b_cam["width"] == d_cam["width"]
                and b_cam["height"] == d_cam["height"]
            )
            if len(b_cam["params"]) == len(d_cam["params"]):
                intr_diff = max(
                    (abs(x - y) for x, y in zip(b_cam["params"], d_cam["params"])),
                    default=0.0,
                )
            else:
                intr_diff = float("inf")

        max_trans_mm = max(max_trans_mm, trans_mm)
        max_rot_deg = max(max_rot_deg, rot_deg)
        max_intr_diff = max(max_intr_diff, intr_diff)
        per_camera[name] = {
            "translation_mm": round(trans_mm, 4),
            "rotation_deg": round(rot_deg, 4),
            "intrinsics_max_diff": round(intr_diff, 6) if math.isfinite(intr_diff) else None,
            "intrinsics_model_match": intr_model_match,
        }

    exact = (
        not missing_in_dyn
        and max_trans_mm < 1e-3
        and max_rot_deg < 1e-3
        and max_intr_diff < 1e-5
    )
    return {
        "cameras_compared": len(common),
        "missing_in_dynamic": missing_in_dyn,
        "extra_in_dynamic": extra_in_dyn,
        "max_translation_mm": round(max_trans_mm, 4),
        "max_rotation_deg": round(max_rot_deg, 4),
        "max_intrinsics_diff": round(max_intr_diff, 6) if math.isfinite(max_intr_diff) else None,
        "calibration_exact_match": exact,
        "per_camera": per_camera,
    }
