"""rtsp_capture.scale_calibration

Guided camera-pair physical distance measurement module for real-world 4DGS
scale calibration.

Generates a compact, well-conditioned set of camera pairs to measure physically
on the rig, validates and converts measurements (mm / cm / m -> meters), stores
them at the rig level (``rig_scale_measurements.json`` alongside ``cameras.yaml``),
and copies them into each recording session directory.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import statistics
import struct
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
RIG_SCALE_FILENAME = "rig_scale_measurements.json"
SESSION_SCALE_FILENAME = "scale_measurements.json"

UNIT_TO_METERS: dict[str, float] = {
    "mm": 1e-3,
    "cm": 1e-2,
    "m": 1.0,
}

VALID_STATUSES = ("pending", "measured", "skipped")


def _utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _natural_sort_key(text: str) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def canonical_pair(cam_a: str, cam_b: str) -> tuple[str, str, str]:
    """Return canonically ordered ``(cam_a, cam_b, pair_id)``."""
    a, b = cam_a.strip(), cam_b.strip()
    if not a or not b:
        raise ValueError("Camera IDs must be non-empty.")
    if a == b:
        raise ValueError(f"A camera cannot be paired with itself ({a}).")
    ordered = sorted((a, b), key=_natural_sort_key)
    return ordered[0], ordered[1], f"{ordered[0]}__{ordered[1]}"


def to_meters(value: float, unit: str) -> float:
    """Convert a positive physical distance to meters."""
    if unit not in UNIT_TO_METERS:
        raise ValueError(f"Unsupported unit {unit!r}; expected one of {tuple(UNIT_TO_METERS)}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Distance must be a finite positive number, got {value!r}")
    return round(val * UNIT_TO_METERS[unit], 6)


@dataclass
class CameraPairMeasurement:
    pair_id: str
    cam_a: str
    cam_b: str
    reason: str = "Manual pair"
    distance_m: float | None = None
    raw_value: float | None = None
    unit: str = "mm"
    status: str = "pending"  # "pending" | "measured" | "skipped"
    measured_at: str | None = None
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraPairMeasurement:
        a, b, pid = canonical_pair(str(data["cam_a"]), str(data["cam_b"]))
        status = str(data.get("status", "pending"))
        if status not in VALID_STATUSES:
            status = "pending"
        unit = str(data.get("unit", "mm"))
        if unit not in UNIT_TO_METERS:
            unit = "mm"
        dist_m = data.get("distance_m")
        raw_v = data.get("raw_value")
        return cls(
            pair_id=pid,
            cam_a=a,
            cam_b=b,
            reason=str(data.get("reason", "Manual pair")),
            distance_m=float(dist_m) if dist_m is not None else None,
            raw_value=float(raw_v) if raw_v is not None else None,
            unit=unit,
            status=status,
            measured_at=data.get("measured_at"),
            notes=str(data.get("notes", "")),
        )


@dataclass
class ScaleCalibrationStore:
    schema_version: str = SCHEMA_VERSION
    updated_at: str = field(default_factory=_utc_now_iso)
    reference_point: str = "front_lens_center"
    default_unit: str = "mm"
    cameras: list[str] = field(default_factory=list)
    pairs: list[CameraPairMeasurement] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "updated_at": self.updated_at,
            "reference_point": self.reference_point,
            "default_unit": self.default_unit,
            "cameras": list(self.cameras),
            "pairs": [asdict(p) for p in self.pairs],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScaleCalibrationStore:
        pairs_raw = data.get("pairs") or []
        pairs: list[CameraPairMeasurement] = []
        seen: set[str] = set()
        for item in pairs_raw:
            try:
                p = CameraPairMeasurement.from_dict(item)
            except (KeyError, ValueError, TypeError):
                continue
            if p.pair_id not in seen:
                seen.add(p.pair_id)
                pairs.append(p)
        unit = str(data.get("default_unit", "mm"))
        if unit not in UNIT_TO_METERS:
            unit = "mm"
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            updated_at=str(data.get("updated_at", _utc_now_iso())),
            reference_point=str(data.get("reference_point", "front_lens_center")),
            default_unit=unit,
            cameras=[str(c) for c in (data.get("cameras") or [])],
            pairs=pairs,
        )


def generate_recommended_pairs(
    camera_ids: list[str],
    target_count: int | None = None,
    default_unit: str = "mm",
) -> list[CameraPairMeasurement]:
    """Generate a compact, well-conditioned list of camera pairs to measure.

    Prioritizes long cross-rig baselines (minimizing relative measurement error)
    plus connecting chords so the measured graph spans the rig with redundancy.
    """
    cams = sorted(dict.fromkeys(camera_ids), key=_natural_sort_key)
    n = len(cams)
    if n < 2:
        return []

    max_pairs = n * (n - 1) // 2
    if n == 2:
        default_count = 1
    elif n == 3:
        default_count = 3
    else:
        default_count = min(max(4, n // 2 + 2), 8, max_pairs)

    count = max(1, min(max_pairs, target_count if target_count is not None else default_count))

    chosen: list[CameraPairMeasurement] = []
    seen: set[str] = set()

    def _add(i: int, j: int, reason: str) -> None:
        if len(chosen) >= count:
            return
        a, b, pid = canonical_pair(cams[i], cams[j])
        if pid in seen:
            return
        seen.add(pid)
        chosen.append(CameraPairMeasurement(
            pair_id=pid,
            cam_a=a,
            cam_b=b,
            reason=reason,
            unit=default_unit,
        ))

    if n == 2:
        _add(0, 1, "Primary baseline")
        return chosen

    if n == 3:
        _add(0, 1, "Triangle baseline")
        _add(1, 2, "Triangle baseline")
        _add(0, 2, "Triangle closing baseline")
        return chosen

    # 1. Opposite / cross-rig long baselines
    half = n // 2
    for i in range(half):
        _add(i, (i + half) % n, "Cross-rig long baseline")
    if n % 2 == 1:
        _add(0, n - 1, "Cross-rig closing baseline")

    # 2. Connecting chords so the measurement graph is connected & redundant
    quarter = max(1, n // 4)
    chord_indices = [
        (0, quarter, "Triangulation chord"),
        (quarter, half, "Triangulation chord"),
        (half, min(n - 1, half + quarter), "Triangulation chord"),
        (0, n - 1, "Perimeter closing chord"),
    ]
    for i, j, reason in chord_indices:
        if i != j:
            _add(i, j, reason)

    # 3. Fill any remaining requested slots ordered by descending circular spacing
    if len(chosen) < count:
        candidates: list[tuple[int, int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                circ_dist = min(j - i, n - (j - i))
                candidates.append((-circ_dist, i, j))
        candidates.sort()
        for _, i, j in candidates:
            _add(i, j, "Additional redundant baseline")
            if len(chosen) >= count:
                break

    return chosen


def summarize_scale_calibration(store: ScaleCalibrationStore) -> dict[str, Any]:
    measured = [p for p in store.pairs if p.status == "measured" and p.distance_m is not None]
    pending = [p for p in store.pairs if p.status == "pending"]
    skipped = [p for p in store.pairs if p.status == "skipped"]
    covered: set[str] = set()
    for p in measured:
        covered.add(p.cam_a)
        covered.add(p.cam_b)
    return {
        "total_pairs": len(store.pairs),
        "measured_count": len(measured),
        "pending_count": len(pending),
        "skipped_count": len(skipped),
        "cameras_covered": sorted(covered, key=_natural_sort_key),
        "cameras_covered_count": len(covered),
        "total_cameras": len(store.cameras),
        "ready": len(measured) >= 1,
        "recommended_met": len(measured) >= min(3, len(store.pairs)) if store.pairs else False,
    }


def load_scale_calibration(
    path: Path,
    camera_ids: list[str],
) -> ScaleCalibrationStore:
    """Load rig scale calibration from disk, or initialize a recommended plan."""
    sorted_cams = sorted(dict.fromkeys(camera_ids), key=_natural_sort_key)
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            store = ScaleCalibrationStore.from_dict(raw)
            store.cameras = sorted_cams
            if not store.pairs and len(sorted_cams) >= 2:
                store.pairs = generate_recommended_pairs(sorted_cams, default_unit=store.default_unit)
            return store
        except Exception:
            pass

    return ScaleCalibrationStore(
        cameras=sorted_cams,
        pairs=generate_recommended_pairs(sorted_cams),
    )


def save_scale_calibration(path: Path, store: ScaleCalibrationStore) -> Path:
    """Atomically persist scale calibration JSON to disk."""
    store.updated_at = _utc_now_iso()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(store.to_dict(), indent=2), encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def copy_scale_calibration_to_session(
    rig_path: Path,
    session_dir: Path,
    store: ScaleCalibrationStore | None = None,
) -> tuple[Path | None, int]:
    """Copy rig scale measurements into a recording session folder if any pairs are measured."""
    measured_count = 0
    if store is not None:
        measured_count = sum(
            1 for p in store.pairs if p.status == "measured" and p.distance_m is not None
        )
    elif rig_path.exists():
        try:
            loaded = ScaleCalibrationStore.from_dict(json.loads(rig_path.read_text(encoding="utf-8")))
            measured_count = sum(
                1 for p in loaded.pairs if p.status == "measured" and p.distance_m is not None
            )
            store = loaded
        except Exception:
            return None, 0

    if measured_count <= 0:
        return None, 0

    dest = session_dir / SESSION_SCALE_FILENAME
    session_dir.mkdir(parents=True, exist_ok=True)
    if rig_path.exists():
        shutil.copy2(rig_path, dest)
    elif store is not None:
        save_scale_calibration(dest, store)
    return dest, measured_count


# ==========================================================================
# COLMAP Pose Loading & Real-World Scale Solver
# ==========================================================================

_CAM_NAME_PATTERNS = (
    re.compile(r"(?:^|[/\\])(cam\d+)(?:[/\\._-]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[/\\])image(\d+)\.[a-z0-9]+$", re.IGNORECASE),
    re.compile(r"(?:^|[/\\])(\d+)\.[a-z0-9]+$", re.IGNORECASE),
)


def _normalize_cam_id(raw_name: str, known_cameras: set[str] | None = None) -> str | None:
    """Map a COLMAP image name (e.g. ``image5.jpg``, ``cam05/frame_00001.jpg``, ``cam05.jpg``) to a camera ID."""
    text = raw_name.replace("\\", "/")
    for pat in _CAM_NAME_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        token = m.group(1)
        if token.lower().startswith("cam"):
            num = int(re.sub(r"\D", "", token))
        else:
            num = int(token)
        # Prefer exact match against known camera IDs (handles cam01 vs cam1)
        candidates = [f"cam{num:02d}", f"cam{num}", token.lower()]
        if known_cameras:
            for c in candidates:
                if c in known_cameras:
                    return c
        return candidates[0]
    return None


def _qvec_to_camera_center(
    qw: float, qx: float, qy: float, qz: float,
    tx: float, ty: float, tz: float,
) -> tuple[float, float, float]:
    """Compute COLMAP world-space camera center ``C = -R^T t`` from quaternion + translation."""
    # R = qvec2rotmat([qw, qx, qy, qz])
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qw * qz)
    r02 = 2.0 * (qx * qz + qw * qy)

    r10 = 2.0 * (qx * qy + qw * qz)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qw * qx)

    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

    # C = -R^T @ t
    cx = -(r00 * tx + r10 * ty + r20 * tz)
    cy = -(r01 * tx + r11 * ty + r21 * tz)
    cz = -(r02 * tx + r12 * ty + r22 * tz)
    return (cx, cy, cz)


def resolve_colmap_images_path(model_path: Path) -> Path:
    """Locate ``images.bin`` or ``images.txt`` from a scene dir, sparse dir, or direct file path."""
    p = Path(model_path)
    if p.is_file():
        return p
    if not p.exists():
        raise FileNotFoundError(f"Model path does not exist: {p}")

    candidates = [
        p / "images.bin",
        p / "images.txt",
        p / "sparse_" / "images.bin",
        p / "sparse_" / "images.txt",
        p / "sparse" / "0" / "images.bin",
        p / "sparse" / "0" / "images.txt",
        p / "sparse" / "images.bin",
        p / "sparse" / "images.txt",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not find COLMAP images.bin or images.txt under: {p}"
    )


def _read_colmap_images_binary(path: Path) -> list[tuple[str, tuple[float, float, float]]]:
    entries: list[tuple[str, tuple[float, float, float]]] = []
    with path.open("rb") as fh:
        num_images = struct.unpack("<Q", fh.read(8))[0]
        for _ in range(num_images):
            _, qw, qx, qy, qz, tx, ty, tz, _ = struct.unpack("<idddddddi", fh.read(64))
            chars = bytearray()
            while True:
                ch = fh.read(1)
                if not ch or ch == b"\x00":
                    break
                chars.extend(ch)
            name = chars.decode("utf-8", errors="replace")
            num_pts2d = struct.unpack("<Q", fh.read(8))[0]
            fh.seek(num_pts2d * 24, os.SEEK_CUR)
            entries.append((name, _qvec_to_camera_center(qw, qx, qy, qz, tx, ty, tz)))
    return entries


def _read_colmap_images_text(path: Path) -> list[tuple[str, tuple[float, float, float]]]:
    entries: list[tuple[str, tuple[float, float, float]]] = []
    with path.open("r", encoding="utf-8") as fh:
        # Preserve empty 2D-point lines (COLMAP images.txt has 2 lines per image)
        raw_lines = [line.rstrip("\r\n") for line in fh if not line.lstrip().startswith("#")]
    i = 0
    while i < len(raw_lines):
        header = raw_lines[i].strip()
        if not header:
            i += 1
            continue
        parts = header.split()
        if len(parts) >= 10:
            qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
            name = " ".join(parts[9:])
            entries.append((name, _qvec_to_camera_center(qw, qx, qy, qz, tx, ty, tz)))
        i += 2  # skip the companion 2D-points line (which may be empty)
    return entries


def load_colmap_camera_centers(
    model_path: Path,
    known_cameras: set[str] | None = None,
    camera_map: dict[str, str] | None = None,
) -> tuple[dict[str, tuple[float, float, float]], Path]:
    """Load camera optical centers ``{camera_id: (cx, cy, cz)}`` from a COLMAP sparse model.

    If multiple frames exist for the same camera (e.g. ``cam01/frame_00001.jpg``),
    their centers are averaged.
    """
    images_file = resolve_colmap_images_path(model_path)
    if images_file.suffix.lower() == ".bin":
        raw_entries = _read_colmap_images_binary(images_file)
    elif images_file.suffix.lower() == ".txt":
        raw_entries = _read_colmap_images_text(images_file)
    else:
        raise ValueError(f"Unsupported COLMAP images file format: {images_file.name}")

    grouped: dict[str, list[tuple[float, float, float]]] = {}
    for name, center in raw_entries:
        cid: str | None = None
        if camera_map:
            cid = camera_map.get(name) or camera_map.get(Path(name).name)
        if cid is None:
            cid = _normalize_cam_id(name, known_cameras=known_cameras)
        if cid is not None:
            grouped.setdefault(cid, []).append(center)

    centers: dict[str, tuple[float, float, float]] = {}
    for cid, pts in grouped.items():
        n = len(pts)
        centers[cid] = (
            sum(p[0] for p in pts) / n,
            sum(p[1] for p in pts) / n,
            sum(p[2] for p in pts) / n,
        )
    return centers, images_file


def _euclid3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def solve_scale(
    measurements: Path | ScaleCalibrationStore,
    model_path: Path,
    outlier_rel_thresh: float = 0.10,
    camera_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Estimate the metric scale factor (meters per COLMAP/4DGS scene unit).

    Uses origin-constrained least squares ``s = sum(d_real * d_colmap) / sum(d_colmap^2)``
    with robust median-based outlier flagging and inlier refitting.
    """
    if isinstance(measurements, ScaleCalibrationStore):
        store = measurements
        meas_source = None
    else:
        meas_path = Path(measurements)
        if not meas_path.exists():
            raise FileNotFoundError(f"Scale measurements file not found: {meas_path}")
        store = ScaleCalibrationStore.from_dict(json.loads(meas_path.read_text(encoding="utf-8")))
        meas_source = str(meas_path)

    measured_pairs = [
        p for p in store.pairs if p.status == "measured" and p.distance_m is not None and p.distance_m > 0
    ]
    if not measured_pairs:
        raise ValueError("No measured camera pairs found in scale calibration data.")

    known_cams = set(store.cameras) | {p.cam_a for p in measured_pairs} | {p.cam_b for p in measured_pairs}
    centers, images_file = load_colmap_camera_centers(
        Path(model_path),
        known_cameras=known_cams,
        camera_map=camera_map,
    )

    matched: list[dict[str, Any]] = []
    skipped_missing: list[dict[str, Any]] = []
    for p in measured_pairs:
        if p.cam_a not in centers or p.cam_b not in centers:
            missing = [c for c in (p.cam_a, p.cam_b) if c not in centers]
            skipped_missing.append({"pair_id": p.pair_id, "missing_cameras": missing})
            continue
        d_colmap = _euclid3(centers[p.cam_a], centers[p.cam_b])
        if d_colmap <= 1e-12:
            skipped_missing.append({"pair_id": p.pair_id, "missing_cameras": ["degenerate_zero_baseline"]})
            continue
        d_real = float(p.distance_m)
        matched.append({
            "pair_id": p.pair_id,
            "cam_a": p.cam_a,
            "cam_b": p.cam_b,
            "measured_m": d_real,
            "colmap_dist": d_colmap,
            "pair_scale_m_per_unit": d_real / d_colmap,
        })

    if not matched:
        raise ValueError(
            f"None of the {len(measured_pairs)} measured pairs matched cameras in {images_file}. "
            f"Found COLMAP cameras: {sorted(centers.keys(), key=_natural_sort_key)}"
        )

    all_ratios = [m["pair_scale_m_per_unit"] for m in matched]
    scale_median = float(statistics.median(all_ratios))
    scale_ols_all = sum(m["measured_m"] * m["colmap_dist"] for m in matched) / sum(
        m["colmap_dist"] ** 2 for m in matched
    )

    # Outlier detection relative to robust median scale
    inliers: list[dict[str, Any]] = []
    for m in matched:
        rel_dev = abs(m["pair_scale_m_per_unit"] - scale_median) / scale_median if scale_median > 0 else 0.0
        m["is_outlier"] = len(matched) >= 3 and rel_dev > outlier_rel_thresh
        if not m["is_outlier"]:
            inliers.append(m)

    if not inliers:
        # Fallback: keep all if every point exceeded threshold
        for m in matched:
            m["is_outlier"] = False
        inliers = matched

    # Inlier-refined OLS scale (primary recommended scale)
    scale_m_per_unit = sum(m["measured_m"] * m["colmap_dist"] for m in inliers) / sum(
        m["colmap_dist"] ** 2 for m in inliers
    )

    pair_results: list[dict[str, Any]] = []
    inlier_sq_errs: list[float] = []
    inlier_abs_errs: list[float] = []
    inlier_rel_errs: list[float] = []

    for m in matched:
        pred_m = scale_m_per_unit * m["colmap_dist"]
        res_m = pred_m - m["measured_m"]
        rel_pct = 100.0 * abs(res_m) / m["measured_m"]
        row = {
            "pair_id": m["pair_id"],
            "cam_a": m["cam_a"],
            "cam_b": m["cam_b"],
            "measured_m": round(m["measured_m"], 6),
            "colmap_dist": round(m["colmap_dist"], 6),
            "predicted_m": round(pred_m, 6),
            "residual_m": round(res_m, 6),
            "residual_mm": round(res_m * 1000.0, 2),
            "rel_error_pct": round(rel_pct, 3),
            "pair_scale_m_per_unit": round(m["pair_scale_m_per_unit"], 6),
            "is_outlier": m["is_outlier"],
        }
        pair_results.append(row)
        if not m["is_outlier"]:
            inlier_sq_errs.append(res_m * res_m)
            inlier_abs_errs.append(abs(res_m))
            inlier_rel_errs.append(rel_pct)

    inlier_ratios = [m["pair_scale_m_per_unit"] for m in inliers]
    scale_std = float(statistics.stdev(inlier_ratios)) if len(inlier_ratios) >= 2 else 0.0
    scale_rel_std_pct = (100.0 * scale_std / scale_m_per_unit) if scale_m_per_unit > 0 else 0.0
    rmse_m = math.sqrt(sum(inlier_sq_errs) / len(inlier_sq_errs))
    mae_m = sum(inlier_abs_errs) / len(inlier_abs_errs)
    max_abs_m = max(inlier_abs_errs)

    return {
        "schema_version": SCHEMA_VERSION,
        "solved_at": _utc_now_iso(),
        "reference_point": store.reference_point,
        "measurements_source": meas_source,
        "colmap_images_file": str(images_file),
        "meters_per_scene_unit": round(scale_m_per_unit, 8),
        "mm_per_scene_unit": round(scale_m_per_unit * 1000.0, 5),
        "scene_units_per_meter": round(1.0 / scale_m_per_unit, 6),
        "estimators": {
            "inlier_ols_m_per_unit": round(scale_m_per_unit, 8),
            "all_ols_m_per_unit": round(scale_ols_all, 8),
            "median_m_per_unit": round(scale_median, 8),
            "inlier_ratio_std_m_per_unit": round(scale_std, 8),
            "inlier_ratio_rel_std_pct": round(scale_rel_std_pct, 3),
        },
        "fit_quality": {
            "n_pairs_measured": len(measured_pairs),
            "n_pairs_matched": len(matched),
            "n_inliers": len(inliers),
            "n_outliers": len(matched) - len(inliers),
            "outlier_rel_thresh": outlier_rel_thresh,
            "rmse_mm": round(rmse_m * 1000.0, 2),
            "mae_mm": round(mae_m * 1000.0, 2),
            "max_abs_error_mm": round(max_abs_m * 1000.0, 2),
            "mean_rel_error_pct": round(sum(inlier_rel_errs) / len(inlier_rel_errs), 3),
        },
        "pairs": pair_results,
        "skipped_pairs": skipped_missing,
        "colmap_camera_centers": {
            cid: [round(v, 6) for v in centers[cid]]
            for cid in sorted(centers.keys(), key=_natural_sort_key)
        },
    }


def write_scale_solution(solution: dict[str, Any], out_path: Path) -> Path:
    """Atomically write ``scene_scale.json``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(solution, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path

