"""Export a 4DGS orchestrator run into a compact, GPU-ready visualization bundle."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from . import BUNDLE_VERSION
from .colmap import load_colmap_cameras

SH_C0 = 0.28209479177387814
UNLABELED_U16 = 0xFFFF

# 20 distinct sRGB colors (Tab20-inspired, high contrast on dark background)
DEFAULT_PALETTE: list[list[float]] = [
    [0.122, 0.467, 0.706],
    [1.000, 0.498, 0.055],
    [0.173, 0.627, 0.173],
    [0.839, 0.153, 0.157],
    [0.580, 0.404, 0.741],
    [0.549, 0.337, 0.294],
    [0.890, 0.467, 0.761],
    [0.737, 0.741, 0.133],
    [0.090, 0.745, 0.812],
    [0.682, 0.780, 0.910],
    [1.000, 0.733, 0.471],
    [0.596, 0.875, 0.541],
    [1.000, 0.596, 0.588],
    [0.773, 0.690, 0.835],
    [0.769, 0.612, 0.580],
    [0.969, 0.714, 0.824],
    [0.859, 0.859, 0.553],
    [0.620, 0.855, 0.898],
    [0.980, 0.800, 0.200],
    [0.400, 0.900, 0.650],
]

_PLY_TYPE_MAP: dict[str, str] = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def read_gaussian_ply(ply_path: Path) -> dict[str, np.ndarray]:
    """Fast numpy reader for binary_little_endian 3DGS point_cloud.ply files."""
    with open(ply_path, "rb") as fid:
        header_lines: list[str] = []
        while True:
            line = fid.readline()
            if not line:
                raise ValueError(f"Unexpected EOF in PLY header: {ply_path}")
            text = line.decode("ascii", errors="strict").strip()
            header_lines.append(text)
            if text == "end_header":
                break
        data_offset = fid.tell()

        n_verts = 0
        in_vertex = False
        fields: list[tuple[str, str]] = []
        fmt = ""
        for line in header_lines:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n_verts = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError(f"Unsupported list property in PLY: {line}")
                dtype_code = _PLY_TYPE_MAP.get(parts[1])
                if dtype_code is None:
                    raise ValueError(f"Unsupported PLY property type: {parts[1]}")
                fields.append((parts[2], "<" + dtype_code))

        if fmt != "binary_little_endian":
            raise ValueError(f"Expected binary_little_endian PLY, got {fmt!r}")
        if n_verts <= 0:
            raise ValueError(f"PLY has no vertices: {ply_path}")

        dt = np.dtype(fields)
        fid.seek(data_offset)
        raw = np.frombuffer(fid.read(n_verts * dt.itemsize), dtype=dt)

    xyz = np.column_stack([raw["x"], raw["y"], raw["z"]]).astype(np.float32)

    if "f_dc_0" in raw.dtype.names:
        f_dc = np.column_stack([raw["f_dc_0"], raw["f_dc_1"], raw["f_dc_2"]]).astype(np.float32)
        rgb = np.clip(0.5 + SH_C0 * f_dc, 0.0, 1.0)
    elif "red" in raw.dtype.names:
        rgb = np.column_stack([raw["red"], raw["green"], raw["blue"]]).astype(np.float32) / 255.0
    else:
        rgb = np.full((n_verts, 3), 0.75, dtype=np.float32)

    if "opacity" in raw.dtype.names:
        opac_raw = np.asarray(raw["opacity"], dtype=np.float32)
        opacity = (1.0 / (1.0 + np.exp(-np.clip(opac_raw, -30.0, 30.0)))).astype(np.float32)
    else:
        opacity = np.ones((n_verts,), dtype=np.float32)

    if "scale_0" in raw.dtype.names:
        scale_raw = np.column_stack([raw["scale_0"], raw["scale_1"], raw["scale_2"]]).astype(np.float32)
        scale = np.exp(np.clip(scale_raw, -20.0, 10.0)).astype(np.float32)
    else:
        scale = np.full((n_verts, 3), 0.01, dtype=np.float32)

    if "rot_0" in raw.dtype.names:
        rot = np.column_stack([raw["rot_0"], raw["rot_1"], raw["rot_2"], raw["rot_3"]]).astype(np.float32)
        norms = np.linalg.norm(rot, axis=1, keepdims=True)
        rot = np.where(norms > 1e-8, rot / np.maximum(norms, 1e-8), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    else:
        rot = np.zeros((n_verts, 4), dtype=np.float32)
        rot[:, 0] = 1.0

    return {
        "xyz": xyz,
        "rgb": rgb,
        "opacity": opacity,
        "scale": scale,
        "rot": rot,
    }


def _find_latest_ply(model_dir: Path) -> Path | None:
    pc_dir = model_dir / "point_cloud"
    if not pc_dir.is_dir():
        return None
    best_iter = -1
    best_ply: Path | None = None
    for sub in pc_dir.iterdir():
        if not sub.is_dir():
            continue
        m = re.match(r"iteration_(\d+)$", sub.name)
        if m:
            ply = sub / "point_cloud.ply"
            if ply.is_file() and int(m.group(1)) > best_iter:
                best_iter = int(m.group(1))
                best_ply = ply
    return best_ply


def _resolve_run_sources(run_dir: Path) -> dict[str, Any]:
    """Locate PLY, trajectories, segmentations, cameras, and eval JSONs inside a run dir."""
    manifest_path = run_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    artifacts = manifest.get("artifacts", {})

    # 1. Trained PLY
    ply_path: Path | None = None
    model_art = artifacts.get("model", {})
    if model_art.get("path"):
        ply_path = _find_latest_ply(Path(model_art["path"]))
    if ply_path is None:
        ply_path = _find_latest_ply(run_dir / "train_out")
    if ply_path is None:
        direct_ply = run_dir / "point_cloud.ply"
        if direct_ply.is_file():
            ply_path = direct_ply
    if ply_path is None:
        raise FileNotFoundError(f"Could not locate trained point_cloud.ply under {run_dir}")

    # 2. Trajectories
    traj_path: Path | None = None
    traj_art = artifacts.get("trajectories", {})
    if traj_art.get("path") and Path(traj_art["path"]).is_file():
        traj_path = Path(traj_art["path"])
    elif (run_dir / "trajectories.npz").is_file():
        traj_path = run_dir / "trajectories.npz"

    # 3. Segmentation tracks (all segmentation*.npz + gt_segmentation.npz)
    seg_tracks: dict[str, Path] = {}
    for p in sorted(run_dir.glob("segmentation*.npz")):
        stem = p.stem
        if stem == "segmentation":
            prod = artifacts.get("segmentation", {}).get("producing_stage", "")
            label = prod.split(".")[-1] if "." in prod else "default"
            track_name = f"pred_{label}" if label else "pred_default"
        else:
            track_name = stem.replace("segmentation_", "")
        seg_tracks[track_name] = p

    gt_art = artifacts.get("gt_segmentation", {})
    gt_candidates: list[Path] = []
    if gt_art.get("path"):
        gt_candidates.append(Path(gt_art["path"]))
    if (run_dir / "gt_segmentation.npz").is_file():
        gt_candidates.append(run_dir / "gt_segmentation.npz")
    for gc in gt_candidates:
        if gc.is_file():
            seg_tracks["ground_truth"] = gc
            break

    # 4. COLMAP sparse_ directory + scene_scale.json
    sparse_dir: Path | None = None
    scene_dir: Path | None = None
    scene_art = artifacts.get("scene", {})
    if scene_art.get("path") and Path(scene_art["path"]).is_dir():
        scene_dir = Path(scene_art["path"])
    else:
        for cand in run_dir.glob("convert_out/data/multipleview/*"):
            if cand.is_dir():
                scene_dir = cand
                break
    if scene_dir is not None:
        if (scene_dir / "sparse_").is_dir():
            sparse_dir = scene_dir / "sparse_"
        elif (scene_dir / "sparse" / "0").is_dir():
            sparse_dir = scene_dir / "sparse" / "0"

    scene_scale: dict[str, Any] = {}
    if scene_dir is not None and (scene_dir / "scene_scale.json").is_file():
        try:
            scene_scale = json.loads((scene_dir / "scene_scale.json").read_text(encoding="utf-8"))
        except Exception:
            scene_scale = {}

    # 5. Eval metrics (best effort)
    eval_metrics: dict[str, Any] = {}
    for ep in sorted(run_dir.glob("seg_eval_result*.json")):
        try:
            data = json.loads(ep.read_text(encoding="utf-8"))
            eval_metrics[ep.stem] = {
                k: data[k]
                for k in ("ari", "ari_within_roi", "mean_iou", "n_pred_clusters", "n_gt_parts")
                if k in data
            }
        except Exception:
            pass

    fps = 24.0
    cfg = manifest.get("resolved_config", {})
    if isinstance(cfg.get("amp"), dict) and cfg["amp"].get("video_fps"):
        fps = float(cfg["amp"]["video_fps"])

    return {
        "run_name": run_dir.name,
        "preset": manifest.get("preset", ""),
        "ply_path": ply_path,
        "traj_path": traj_path,
        "seg_tracks": seg_tracks,
        "sparse_dir": sparse_dir,
        "scene_scale": scene_scale,
        "eval_metrics": eval_metrics,
        "fps": fps,
    }


def _compress_trajectories_svd(
    traj: np.ndarray, n_modes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compress (N, T, 3) trajectories into mean_pos + K temporal principal modes.

    Returns:
        mean_pos: (N, 3) float32
        basis_weights: (T, K) float32
        coeffs: (N, K, 3) float16
        rmse: float (mean 3D reconstruction error across all Gaussians & frames)
        var_explained: float in [0, 1]
    """
    n, t, _ = traj.shape
    k = max(1, min(n_modes, t))
    mean_pos = traj.mean(axis=1, dtype=np.float64).astype(np.float32)
    disp = (traj - mean_pos[:, None, :]).astype(np.float32)

    # Temporal Gram matrix C (T x T) = sum_{i, c} disp[i, :, c]^T disp[i, :, c]
    # Reshape disp to (N*3, T) -> C = disp_2d.T @ disp_2d without allocating a giant copy.
    disp_2d = np.transpose(disp, (0, 2, 1)).reshape(n * 3, t)
    gram = np.zeros((t, t), dtype=np.float64)
    chunk = 65536
    for start in range(0, disp_2d.shape[0], chunk):
        block = disp_2d[start : start + chunk].astype(np.float64)
        gram += block.T @ block

    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    total_var = float(eigvals.sum())
    basis = eigvecs[:, :k].astype(np.float32)  # (T, K)
    var_explained = float(eigvals[:k].sum() / total_var) if total_var > 1e-12 else 1.0

    # Project disp (N, T, 3) onto basis (T, K) -> coeffs (N, K, 3)
    coeffs_f32 = np.einsum("ntc,tk->nkc", disp, basis, optimize=True)
    coeffs_f16 = np.clip(coeffs_f32, -65000.0, 65000.0).astype(np.float16)

    # Measure reconstruction RMSE on a subsample (fast & accurate)
    sample_n = min(n, 20_000)
    sample_idx = np.linspace(0, n - 1, sample_n, dtype=np.int64)
    recon = np.einsum("nkc,tk->ntc", coeffs_f16[sample_idx].astype(np.float32), basis)
    err = recon - disp[sample_idx]
    rmse = float(np.sqrt(np.mean(np.sum(err * err, axis=-1))))

    return mean_pos, basis, coeffs_f16, rmse, var_explained


def _pack_splats_binary(
    mean_pos: np.ndarray,
    rot: np.ndarray,
    scale: np.ndarray,
    opacity: np.ndarray,
    rgb: np.ndarray,
) -> bytes:
    """Pack N Gaussians into tightly aligned 32-byte WGSL-ready records.

    Layout per Gaussian (32 bytes, little-endian):
      0..12 : mean_pos [f32; 3]
      12..16: rot_packed u32  (4 x i8 snorm: w, x, y, z -> WGSL unpack4x8snorm)
      16..20: scale_xy u32    (2 x f16: sx, sy -> WGSL unpack2x16float)
      20..24: scale_z_op u32  (2 x f16: sz, opacity -> WGSL unpack2x16float)
      24..28: color_rgba u32  (4 x u8 unorm: r, g, b, 255 -> WGSL unpack4x8unorm)
      28..32: flags u32       (0)
    """
    n = mean_pos.shape[0]
    out = np.zeros(
        n,
        dtype=np.dtype(
            [
                ("pos", "<f4", (3,)),
                ("rot", "i1", (4,)),
                ("scale_xy", "<f2", (2,)),
                ("scale_z_op", "<f2", (2,)),
                ("color", "u1", (4,)),
                ("flags", "<u4"),
            ]
        ),
    )
    assert out.dtype.itemsize == 32

    out["pos"] = mean_pos.astype(np.float32)

    rot_i8 = np.clip(np.round(rot * 127.0), -127, 127).astype(np.int8)
    out["rot"] = rot_i8

    scale_f16 = np.clip(scale, 0.0, 65000.0).astype(np.float16)
    opac_f16 = np.clip(opacity, 0.0, 1.0).astype(np.float16)
    out["scale_xy"] = scale_f16[:, :2]
    out["scale_z_op"][:, 0] = scale_f16[:, 2]
    out["scale_z_op"][:, 1] = opac_f16

    rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    out["color"][:, :3] = rgb_u8
    out["color"][:, 3] = 255
    out["flags"] = 0

    return out.tobytes()


def _pack_motion_coeffs_binary(coeffs_f16: np.ndarray) -> bytes:
    """Pack (N, K, 3) float16 into (N, K, 4) float16 (8 bytes per mode = 2x u32 in WGSL)."""
    n, k, _ = coeffs_f16.shape
    padded = np.zeros((n, k, 4), dtype="<f2")
    padded[:, :, :3] = coeffs_f16
    return padded.tobytes()


def _compute_track_telemetry(
    labels: np.ndarray,
    traj: np.ndarray | None,
    mean_pos: np.ndarray,
    opacity: np.ndarray,
    fps: float,
) -> dict[str, Any]:
    """Compute per-part 3D centroid trajectories, peak displacements, AABBs, and FFT spectra."""
    unique_ids = sorted(int(v) for v in np.unique(labels) if v != -1)
    n_floaters = int((labels == -1).sum())
    t_len = int(traj.shape[1]) if traj is not None else 1

    # Map arbitrary integer labels to dense contiguous 0..P-1 IDs for GPU indexing
    label_remap: dict[int, int] = {orig: idx for idx, orig in enumerate(unique_ids)}
    dense_u16 = np.full(labels.shape[0], UNLABELED_U16, dtype="<u2")
    parts_info: list[dict[str, Any]] = []

    freqs_hz = np.fft.rfftfreq(t_len, d=1.0 / max(fps, 1e-6)) if t_len > 1 else np.array([0.0])

    for dense_id, orig_id in enumerate(unique_ids):
        mask = labels == orig_id
        dense_u16[mask] = dense_id
        count = int(mask.sum())
        w = opacity[mask].astype(np.float64)
        w_sum = float(w.sum())
        if w_sum < 1e-8:
            w = np.ones((count,), dtype=np.float64)
            w_sum = float(count)
        w_norm = (w / w_sum)[:, None]

        pts = mean_pos[mask]
        aabb_min = pts.min(axis=0).tolist()
        aabb_max = pts.max(axis=0).tolist()

        if traj is not None:
            part_traj = traj[mask]  # (M, T, 3)
            # Weighted centroid per frame: (T, 3)
            centroid_curve = np.einsum("m,mtc->tc", w_norm[:, 0], part_traj, optimize=True).astype(
                np.float64
            )
            mean_centroid = centroid_curve.mean(axis=0)
            disp_curve = centroid_curve - mean_centroid[None, :]
            disp_mag = np.linalg.norm(disp_curve, axis=-1)
            peak_disp = float(disp_mag.max())
            rms_disp = float(np.sqrt(np.mean(disp_mag * disp_mag)))

            # FFT of displacement magnitude & 3-axis combined power spectrum
            if t_len > 1:
                fft_xyz = np.fft.rfft(disp_curve, axis=0)
                # Combined amplitude spectrum across x, y, z (skip DC bin 0 for peak detection)
                fft_mag = (2.0 / t_len) * np.sqrt(np.sum(np.abs(fft_xyz) ** 2, axis=-1))
                fft_mag[0] = 0.0
                dom_idx = int(np.argmax(fft_mag[1:]) + 1) if len(fft_mag) > 1 else 0
                dom_freq_hz = float(freqs_hz[dom_idx])
                dom_cycles = float(dom_idx)
            else:
                fft_mag = np.zeros((1,), dtype=np.float64)
                dom_freq_hz = 0.0
                dom_cycles = 0.0
        else:
            mean_centroid = (w_norm * pts).sum(axis=0)
            centroid_curve = mean_centroid[None, :]
            disp_curve = np.zeros((1, 3), dtype=np.float64)
            peak_disp = 0.0
            rms_disp = 0.0
            fft_mag = np.zeros((1,), dtype=np.float64)
            dom_freq_hz = 0.0
            dom_cycles = 0.0

        color = DEFAULT_PALETTE[dense_id % len(DEFAULT_PALETTE)]
        parts_info.append(
            {
                "id": dense_id,
                "original_label": orig_id,
                "name": f"Part {orig_id}",
                "count": count,
                "color": color,
                "mean_centroid": [round(float(v), 6) for v in mean_centroid],
                "aabb_min": [round(float(v), 6) for v in aabb_min],
                "aabb_max": [round(float(v), 6) for v in aabb_max],
                "peak_displacement": round(peak_disp, 6),
                "rms_displacement": round(rms_disp, 6),
                "dominant_freq_hz": round(dom_freq_hz, 4),
                "dominant_cycles": round(dom_cycles, 2),
                "centroid_curve": [
                    [round(float(c[0]), 6), round(float(c[1]), 6), round(float(c[2]), 6)]
                    for c in centroid_curve
                ],
                "disp_curve": [
                    [round(float(d[0]), 6), round(float(d[1]), 6), round(float(d[2]), 6)]
                    for d in disp_curve
                ],
                "fft_mag": [round(float(v), 6) for v in fft_mag],
            }
        )

    return {
        "dense_u16": dense_u16,
        "label_remap": label_remap,
        "n_parts": len(parts_info),
        "n_floaters": n_floaters,
        "freqs_hz": [round(float(f), 4) for f in freqs_hz],
        "parts": parts_info,
    }


def export_run_bundle(
    run_dir: Path,
    out_dir: Path,
    *,
    n_modes: int = 8,
    min_opacity: float = 0.01,
    max_splats: int | None = None,
) -> dict[str, Any]:
    """Export a trained 4DGS run directory to a portable binary visualization bundle."""
    run_dir = Path(run_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = _resolve_run_sources(run_dir)
    ply = read_gaussian_ply(sources["ply_path"])
    n_orig = int(ply["xyz"].shape[0])

    # Load trajectories if available
    traj: np.ndarray | None = None
    times: np.ndarray = np.array([0.0], dtype=np.float32)
    if sources["traj_path"] is not None:
        t_npz = np.load(sources["traj_path"])
        if "traj" in t_npz and t_npz["traj"].shape[0] == n_orig:
            traj = np.asarray(t_npz["traj"], dtype=np.float32)
            if "times" in t_npz:
                times = np.asarray(t_npz["times"], dtype=np.float32)
            else:
                times = np.linspace(0.0, 1.0, traj.shape[1], endpoint=False, dtype=np.float32)

    # Opacity pruning + importance sorting (descending opacity * mean_scale)
    keep_mask = ply["opacity"] >= float(min_opacity)
    if int(keep_mask.sum()) == 0:
        keep_mask = np.ones((n_orig,), dtype=bool)
    keep_idx = np.flatnonzero(keep_mask)

    mean_scale = ply["scale"][keep_idx].mean(axis=1)
    importance = ply["opacity"][keep_idx] * np.maximum(mean_scale, 1e-6)
    sort_order = np.argsort(importance)[::-1]
    keep_idx = keep_idx[sort_order]

    if max_splats is not None and len(keep_idx) > max_splats:
        keep_idx = keep_idx[:max_splats]

    n_kept = int(len(keep_idx))
    xyz = ply["xyz"][keep_idx]
    rgb = ply["rgb"][keep_idx]
    opacity = ply["opacity"][keep_idx]
    scale = ply["scale"][keep_idx]
    rot = ply["rot"][keep_idx]

    # Temporal motion compression
    if traj is not None:
        traj_kept = traj[keep_idx]
        mean_pos, basis_weights, coeffs_f16, motion_rmse, var_explained = _compress_trajectories_svd(
            traj_kept, n_modes=n_modes
        )
        n_frames = int(traj_kept.shape[1])
        actual_modes = int(basis_weights.shape[1])
    else:
        traj_kept = None
        mean_pos = xyz
        n_frames = 1
        actual_modes = 0
        basis_weights = np.zeros((1, 0), dtype=np.float32)
        coeffs_f16 = np.zeros((n_kept, 0, 3), dtype=np.float16)
        motion_rmse = 0.0
        var_explained = 1.0

    # Write splats.bin & motion_coeffs.bin
    splats_bytes = _pack_splats_binary(mean_pos, rot, scale, opacity, rgb)
    (out_dir / "splats.bin").write_bytes(splats_bytes)

    motion_file: str | None = None
    if actual_modes > 0:
        motion_file = "motion_coeffs.bin"
        (out_dir / motion_file).write_bytes(_pack_motion_coeffs_binary(coeffs_f16))

    # Process all segmentation tracks
    track_entries: list[dict[str, Any]] = []
    telemetry_tracks: dict[str, Any] = {}
    for track_name, seg_path in sources["seg_tracks"].items():
        seg_npz = np.load(seg_path)
        if "labels" not in seg_npz:
            continue
        raw_labels = np.asarray(seg_npz["labels"]).reshape(-1)
        if raw_labels.shape[0] != n_orig:
            continue
        labels_kept = raw_labels[keep_idx]
        n_unique_parts = int(np.unique(labels_kept[labels_kept >= 0]).size)
        if n_unique_parts >= 65535:
            print(
                f"[viz] Skipping track '{track_name}' ({seg_path.name}): "
                f"{n_unique_parts} unique labels exceeds uint16 limit (65534)"
            )
            continue
        t_data = _compute_track_telemetry(
            labels=labels_kept,
            traj=traj_kept,
            mean_pos=mean_pos,
            opacity=opacity,
            fps=sources["fps"],
        )
        bin_name = f"seg_{track_name}.bin"
        (out_dir / bin_name).write_bytes(t_data["dense_u16"].tobytes())

        track_entries.append(
            {
                "name": track_name,
                "file": bin_name,
                "n_parts": t_data["n_parts"],
                "n_floaters": t_data["n_floaters"],
                "source_file": seg_path.name,
            }
        )
        telemetry_tracks[track_name] = {
            "n_parts": t_data["n_parts"],
            "n_floaters": t_data["n_floaters"],
            "freqs_hz": t_data["freqs_hz"],
            "parts": t_data["parts"],
        }

    # Cameras from COLMAP sparse_
    cameras: list[dict[str, Any]] = []
    if sources["sparse_dir"] is not None:
        cameras = load_colmap_cameras(sources["sparse_dir"])

    # Robust scene bounds (1st..99th percentile so outliers don't ruin default camera framing)
    p_lo = np.percentile(mean_pos, 1.0, axis=0)
    p_hi = np.percentile(mean_pos, 99.0, axis=0)
    center = ((p_lo + p_hi) * 0.5).tolist()
    radius = float(np.linalg.norm(p_hi - p_lo) * 0.5)

    manifest = {
        "version": BUNDLE_VERSION,
        "run_name": sources["run_name"],
        "preset": sources["preset"],
        "n_gaussians": n_kept,
        "n_gaussians_original": n_orig,
        "n_frames": n_frames,
        "n_modes": actual_modes,
        "fps": sources["fps"],
        "times": [round(float(t), 6) for t in times],
        "splats_file": "splats.bin",
        "motion_coeffs_file": motion_file,
        "basis_weights": [
            [round(float(v), 7) for v in row] for row in basis_weights.tolist()
        ],
        "motion_stats": {
            "rmse": round(motion_rmse, 6),
            "variance_explained": round(var_explained, 6),
        },
        "scene_bounds": {
            "min": [round(float(v), 6) for v in p_lo],
            "max": [round(float(v), 6) for v in p_hi],
            "center": [round(float(v), 6) for v in center],
            "radius": round(max(radius, 1e-3), 6),
        },
        "scene_scale": sources["scene_scale"],
        "cameras": cameras,
        "segmentation_tracks": track_entries,
        "eval_metrics": sources["eval_metrics"],
    }

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (out_dir / "telemetry.json").write_text(
        json.dumps({"version": BUNDLE_VERSION, "tracks": telemetry_tracks}, separators=(",", ":")),
        encoding="utf-8",
    )

    total_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    manifest["total_size_mb"] = round(total_bytes / (1024 * 1024), 2)
    return manifest
