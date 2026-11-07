#!/usr/bin/env python3
"""Export W9 suspect-Gaussian evidence: attributes, trajectories, per-camera footprints.

Diagnostic-only companion to scripts/export_w9_branch_trajectories.py (W9/T57).
Selects suspect Gaussians from the exported branch trajectories (top target-band
harmonic amplitude and top mean-anchored excursion under the frozen W8
definitions, plus optional visually localized IDs), then exports their full
attribute set and per-camera projected footprints over time. Occlusion is NOT
computed: "visible" here means in-frame with positive depth. Historical
parent/creation provenance stays explicitly unknown.

Outputs:
  <out>.json   suspect attributes + per-camera visibility summaries
  <out>.npz    full per-suspect, per-camera u/v/depth tracks + branch trajectories

Example (inside the CUDA environment):
    python scripts/export_w9_suspect_footprints.py \
        --model_path runs/<run_id>/train_out \
        --configs runs/<run_id>/render_default_arguments_bridge.py \
        --offsets data/multipleview/<scene>/offsets.json \
        --branch-export runs/w9_branch_exports/<run_id>/branch_trajectories.npz \
        --out runs/w9_branch_exports/<run_id>/suspects
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA_VERSION = "w9.suspects.v1"
REPO_ROOT = Path(__file__).resolve().parent.parent
BRANCH_KEYS = {
    "canonical": "canonical_xyz",
    "hexplane_only": "traj_hexplane_only",
    "component_only": "traj_component_only",
    "combined": "traj",
}


def population_metrics(
    traj_m: np.ndarray,
    canonical_m: np.ndarray,
    times_s: np.ndarray,
    *,
    f0_hz: float,
    chunk_size: int = 2048,
) -> dict[str, np.ndarray]:
    """Vectorized frozen W8 per-Gaussian metrics for one branch.

    Returns per-Gaussian arrays: target-band harmonic amplitude (m, 3D norm of
    per-axis [cos, sin] coefficients at f0), per-axis cos/sin coefficients,
    mean-anchored maximum excursion (m), and maximum canonical displacement (m).
    Definitions match scripts/eval_w8_frozen.py::evaluate_trajectory_population.
    """

    traj = np.asarray(traj_m, dtype=np.float64)
    canonical = np.asarray(canonical_m, dtype=np.float64)
    t = np.asarray(times_s, dtype=np.float64).reshape(-1)
    if traj.ndim != 3 or traj.shape[2] != 3:
        raise ValueError(f"traj_m must be (N,T,3), got {traj.shape}")
    n = traj.shape[0]
    if canonical.shape != (n, 3) or t.size != traj.shape[1] or t.size < 3:
        raise ValueError("canonical_m and times_s must match the trajectory array")
    design = np.column_stack((np.ones_like(t), np.cos(2 * np.pi * f0_hz * t), np.sin(2 * np.pi * f0_hz * t)))
    pinv = np.linalg.pinv(design)

    harmonic_amp = np.empty(n, dtype=np.float64)
    cos_coeff = np.empty((n, 3), dtype=np.float64)
    sin_coeff = np.empty((n, 3), dtype=np.float64)
    maximum_excursion = np.empty(n, dtype=np.float64)
    canonical_max = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        raw = traj[start:stop]
        mean = raw.mean(axis=1, keepdims=True)
        centered_norm = np.linalg.norm(raw - mean, axis=2)
        maximum_excursion[start:stop] = centered_norm.max(axis=1)
        canonical_delta = raw - canonical[start:stop][:, None, :]
        canonical_max[start:stop] = np.linalg.norm(canonical_delta, axis=2).max(axis=1)
        coeff = np.stack([raw[:, :, axis] @ pinv.T for axis in range(3)], axis=2)
        cos_coeff[start:stop] = coeff[:, 1, :]
        sin_coeff[start:stop] = coeff[:, 2, :]
        harmonic_amp[start:stop] = np.sqrt(np.sum(coeff[:, 1, :] ** 2 + coeff[:, 2, :] ** 2, axis=1))
    return {
        "harmonic_amplitude_m": harmonic_amp,
        "cos_coeff": cos_coeff,
        "sin_coeff": sin_coeff,
        "maximum_excursion_m": maximum_excursion,
        "canonical_max_displacement_m": canonical_max,
    }


def select_suspects(
    harmonic_amp_m: np.ndarray,
    excursion_m: np.ndarray,
    *,
    top_harmonic: int = 50,
    top_excursion: int = 50,
    extra_indices: Sequence[int] = (),
) -> np.ndarray:
    """Union of top-N harmonic outliers, top-N excursion outliers, and explicit IDs."""

    n = int(np.asarray(harmonic_amp_m).shape[0])
    if np.asarray(excursion_m).shape[0] != n:
        raise ValueError("Metric arrays must cover the same population")
    suspects: set[int] = set()
    if top_harmonic > 0:
        suspects.update(
            int(i) for i in np.argsort(harmonic_amp_m)[-top_harmonic:]
        )
    if top_excursion > 0:
        suspects.update(
            int(i) for i in np.argsort(excursion_m)[-top_excursion:]
        )
    for index in extra_indices:
        index = int(index)
        if index < 0 or index >= n:
            raise ValueError(f"Suspect index {index} out of range for population {n}")
        suspects.add(index)
    return np.asarray(sorted(suspects), dtype=np.int64)


def project_points(
    points_m: np.ndarray,
    world_view_transform,
    full_proj_transform,
    *,
    width: int,
    height: int,
    fovx_rad: float,
) -> dict[str, np.ndarray]:
    """Project (M,3) world points to pixel coordinates and view depth.

    Mirrors the rasterizer convention (row-major transform application). Returns
    u_px, v_px (pixel coordinates, v downward), ndc_x/y, in_frame (bool,
    including positive-depth check), depth_m (positive distance along view axis).
    No occlusion testing.
    """

    import torch

    pts = np.asarray(points_m, dtype=np.float64).reshape(-1, 3)
    hom = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    hom_t = torch.from_numpy(hom).to(dtype=torch.float64, device=world_view_transform.device)
    wvt = world_view_transform.to(dtype=torch.float64)
    fpt = full_proj_transform.to(dtype=torch.float64)
    cam = hom_t @ wvt.t()
    clip = hom_t @ fpt.t()
    depth = (-cam[:, 2]).clamp(min=0.0).cpu().numpy()
    w = clip[:, 3].cpu().numpy()
    safe_w = np.where(np.abs(w) < 1e-12, np.nan, w)
    ndc_x = (clip[:, 0].cpu().numpy() / safe_w)
    ndc_y = (clip[:, 1].cpu().numpy() / safe_w)
    u_px = (ndc_x * 0.5 + 0.5) * float(width)
    v_px = (ndc_y * 0.5 + 0.5) * float(height)
    in_front = cam[:, 2].cpu().numpy() < 0.0
    finite = np.isfinite(ndc_x) & np.isfinite(ndc_y)
    in_frame = finite & in_front & (np.abs(ndc_x) <= 1.0) & (np.abs(ndc_y) <= 1.0)
    tan_half = np.tan(float(fovx_rad) * 0.5)
    focal_px = float(width) / (2.0 * tan_half) if tan_half > 0 else float("nan")
    return {
        "u_px": u_px,
        "v_px": v_px,
        "ndc_x": ndc_x,
        "ndc_y": ndc_y,
        "in_frame": in_frame,
        "depth_m": depth,
        "focal_px": focal_px,
    }


def approximate_footprint_radius_px(scale_m: np.ndarray, depth_m: np.ndarray, focal_px: float) -> np.ndarray:
    """First-order footprint radius: focal_px * s_max / depth. No occlusion."""

    scale = np.asarray(scale_m, dtype=np.float64)
    if scale.ndim == 2:
        scale = scale.max(axis=1)
    depth = np.clip(np.asarray(depth_m, dtype=np.float64), 1e-6, None)
    return np.asarray(focal_px) * scale / depth


def phase_deg(cos_c: float, sin_c: float) -> float:
    """Phasor phase in degrees matching scripts/eval_w8_frozen.fit_harmonic_phasor."""

    return float(np.degrees(np.angle(complex(cos_c, -sin_c))))


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    from argparse import ArgumentParser

    from arguments import ModelHiddenParams, ModelParams, PipelineParams, get_combined_args
    from gaussian_renderer import GaussianModel
    from render_w9_branch_comparisons import group_indices
    from scene import Scene
    from utils.general_utils import safe_state

    parser = ArgumentParser(description=__doc__)
    model = ModelParams(parser, sentinel=True)
    PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--configs", type=str)
    parser.add_argument("--offsets", type=str, default="")
    parser.add_argument("--branch-export", type=str, required=True)
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--f0", type=float, default=5.690745121784875)
    parser.add_argument("--top-harmonic", type=int, default=50)
    parser.add_argument("--top-excursion", type=int, default=50)
    parser.add_argument("--ids", type=str, default="", help="Comma-separated extra suspect indices.")
    parser.add_argument("--cameras", type=str, default="")
    parser.add_argument(
        "--overlay-renders-dir",
        type=str,
        default="",
        help="Optional renders dir; writes per-frame suspect overlay PNGs for --overlay-frames.",
    )
    parser.add_argument("--overlay-variant", type=str, default="combined")
    parser.add_argument("--overlay-frames", type=str, default="0,65,130,195,260")
    args = get_combined_args(parser)
    if args.configs:
        import mmengine
        from utils.params_utils import merge_hparams

        config = mmengine.Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    safe_state(True)

    dataset = model.extract(args)
    model_path = Path(dataset.model_path).resolve()
    run_id = getattr(args, "run_id", "") or model_path.parent.name
    out_value = getattr(args, "out", "")
    out_base = Path(out_value) if out_value else REPO_ROOT / "runs" / "w9_branch_exports" / run_id / "suspects"

    export_path = Path(getattr(args, "branch_export")).resolve()
    with np.load(export_path) as export:
        ids = np.asarray(export["gaussian_ids"]).reshape(-1)
        times = np.asarray(export["physical_times_s"], dtype=np.float64).reshape(-1)
        canonical = np.asarray(export["canonical_xyz"], dtype=np.float64)
        branches = {
            branch: np.asarray(export[key], dtype=np.float64)
            for branch, key in BRANCH_KEYS.items()
            if key in export
        }
        opacity = np.asarray(export["opacity"], dtype=np.float64).reshape(-1) if "opacity" in export else None
        scale = np.asarray(export["scale"], dtype=np.float64) if "scale" in export else None
        responsibilities = np.asarray(export["responsibilities"], dtype=np.float64) if "responsibilities" in export else None
        null_resp = np.asarray(export["null_responsibility"], dtype=np.float64).reshape(-1) if "null_responsibility" in export else None
    n = ids.shape[0]

    metrics: dict[str, dict[str, np.ndarray]] = {}
    for branch, traj in branches.items():
        if branch == "canonical":
            zero = np.zeros(n, dtype=np.float64)
            metrics[branch] = {
                "harmonic_amplitude_m": zero.copy(),
                "cos_coeff": np.zeros((n, 3), dtype=np.float64),
                "sin_coeff": np.zeros((n, 3), dtype=np.float64),
                "maximum_excursion_m": zero.copy(),
                "canonical_max_displacement_m": zero.copy(),
            }
        else:
            metrics[branch] = population_metrics(
                traj, canonical, times, f0_hz=float(getattr(args, "f0", 5.690745121784875))
            )

    extra = [int(v) for v in getattr(args, "ids", "").split(",") if v.strip()]
    suspects = select_suspects(
        metrics["component_only"]["harmonic_amplitude_m"],
        metrics["component_only"]["maximum_excursion_m"],
        top_harmonic=int(getattr(args, "top_harmonic", 50)),
        top_excursion=int(getattr(args, "top_excursion", 50)),
        extra_indices=extra,
    )
    print(f"[w9-suspects] selected {suspects.size} suspects from population {n}")

    gaussians = GaussianModel(dataset.sh_degree, hyperparam.extract(args))
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    if scene.dataset_type != "MultipleView":
        raise ValueError(f"W9 suspect footprints target the multipleview dataset, got {scene.dataset_type!r}")
    # Lazy grouping by dataset index: never materialize all 2610 Camera views.
    train_cameras = scene.getTrainCameras()
    base_dataset = getattr(train_cameras, "dataset", train_cameras)
    names = [str(v) for v in base_dataset.image_cam_names]
    if hasattr(base_dataset, "image_frame_indices"):
        frame_ids = [int(v) for v in base_dataset.image_frame_indices]
    else:
        frame_ids = list(range(len(names)))
    grouped = group_indices(names, frame_ids)
    camera_subset = getattr(args, "cameras", "")
    if camera_subset:
        keep = {c.strip() for c in camera_subset.split(",") if c.strip()}
        unknown = keep - set(grouped)
        if unknown:
            raise ValueError(f"Unknown cameras requested: {sorted(unknown)}; have {sorted(grouped)}")
        grouped = {cam: grouped[cam] for cam in sorted(keep)}

    # ---- per-suspect, per-camera projection tracks ----
    tracks: dict[str, np.ndarray] = {}
    per_camera_summary: dict[str, dict[str, Any]] = {}
    for cam_name, indices in grouped.items():
        # All frames of a static camera share intrinsics/extrinsics, so a single
        # lazily built view supplies the projection transforms for every frame.
        view0 = train_cameras[indices[0]]
        frames = np.asarray([frame_ids[i] for i in indices], dtype=np.int64)
        v_count = len(indices)
        points = np.stack(
            [branches["combined"][suspects][:, i, :] for i in range(v_count)],
            axis=1,
        )  # (S, V, 3)
        proj = project_points(
            points.reshape(-1, 3),
            view0.world_view_transform,
            view0.full_proj_transform,
            width=int(view0.image_width),
            height=int(view0.image_height),
            fovx_rad=float(view0.FoVx),
        )
        del view0
        s_count = suspects.size
        focal_px = float(proj.pop("focal_px"))
        proj = {k: v.reshape(s_count, v_count) for k, v in proj.items()}
        depth = proj["depth_m"]
        scale_sus = scale[suspects] if scale is not None else np.ones((s_count, 3))
        footprint = approximate_footprint_radius_px(
            np.repeat(scale_sus[:, None, :], v_count, axis=1).reshape(-1, 3),
            depth.reshape(-1),
            focal_px,
        ).reshape(s_count, v_count)
        tracks[f"{cam_name}_u_px"] = proj["u_px"].astype(np.float32)
        tracks[f"{cam_name}_v_px"] = proj["v_px"].astype(np.float32)
        tracks[f"{cam_name}_depth_m"] = depth.astype(np.float32)
        tracks[f"{cam_name}_in_frame"] = proj["in_frame"]
        tracks[f"{cam_name}_footprint_radius_px"] = footprint.astype(np.float32)
        tracks[f"{cam_name}_frames"] = frames
        per_camera_summary[cam_name] = {
            "frames": int(v_count),
            "suspects_visible_any_frame": [
                int(s) for s in np.flatnonzero(proj["in_frame"].any(axis=1))
            ],
        }

    # ---- suspect attribute records ----
    records = []
    for row, index in enumerate(suspects.tolist()):
        record: dict[str, Any] = {
            "gaussian_index": int(index),
            "gaussian_id": str(ids[index]),
            "parent_id": "",
            "creation_iteration": -1,
            "existed_before_component_init": -1,
            "canonical_xyz_m": [float(v) for v in canonical[index]],
            "opacity": None if opacity is None else float(opacity[index]),
            "scale_m": None if scale is None else [float(v) for v in scale[index]],
            "component_responsibility": None if responsibilities is None else [float(v) for v in responsibilities[index]],
            "null_responsibility": None if null_resp is None else float(null_resp[index]),
            "direct_evidence_membership_status": "not_available_in_historical_checkpoint",
            "branches": {},
            "cameras": {},
        }
        for branch, m in metrics.items():
            record["branches"][branch] = {
                "target_band_harmonic_amplitude_mm": float(m["harmonic_amplitude_m"][index] * 1000.0),
                "harmonic_amplitude_per_axis_mm": [
                    float(
                        np.hypot(m["cos_coeff"][index, a], m["sin_coeff"][index, a]) * 1000.0
                    )
                    for a in range(3)
                ],
                "harmonic_phase_deg_per_axis": [
                    phase_deg(m["cos_coeff"][index, a], m["sin_coeff"][index, a])
                    for a in range(3)
                ],
                "mean_anchored_total_excursion_mm": float(m["maximum_excursion_m"][index] * 1000.0),
                "canonical_max_displacement_mm": float(
                    m["canonical_max_displacement_m"][index] * 1000.0
                ),
            }
        for cam_name in grouped:
            in_frame = tracks[f"{cam_name}_in_frame"][row]
            frames = tracks[f"{cam_name}_frames"]
            visible_frames = frames[in_frame]
            record["cameras"][cam_name] = {
                "visible_frame_count": int(in_frame.sum()),
                "visible_frames": [int(f) for f in visible_frames],
                "median_footprint_radius_px": (
                    float(np.median(tracks[f"{cam_name}_footprint_radius_px"][row][in_frame]))
                    if in_frame.any()
                    else None
                ),
                "median_depth_m": (
                    float(np.median(tracks[f"{cam_name}_depth_m"][row][in_frame]))
                    if in_frame.any()
                    else None
                ),
            }
        records.append(record)

    # ---- optional overlays on rendered frames ----
    overlay_dir = Path(getattr(args, "overlay_renders_dir", "") or "")
    overlay_written: list[str] = []
    if str(overlay_dir):
        import imageio

        try:
            import cv2
        except ImportError:
            cv2 = None
        overlay_dir = overlay_dir.resolve()
        variant = getattr(args, "overlay_variant", "combined")
        frame_ids = [int(v) for v in getattr(args, "overlay_frames", "").split(",") if v.strip()]
        for cam_name in grouped:
            video = overlay_dir / variant / f"{cam_name}.mp4"
            if not video.is_file():
                print(f"[w9-suspects] overlay skipped (missing {video})")
                continue
            reader = imageio.get_reader(video)
            try:
                for frame_id in frame_ids:
                    try:
                        image = reader.get_data(frame_id)
                    except Exception:
                        continue
                    frame_axis = np.flatnonzero(tracks[f"{cam_name}_frames"] == frame_id)
                    if frame_axis.size == 0:
                        continue
                    fi = int(frame_axis[0])
                    marked = image.copy()
                    for row in range(suspects.size):
                        if tracks[f"{cam_name}_in_frame"][row, fi]:
                            u = int(round(float(tracks[f"{cam_name}_u_px"][row, fi])))
                            v = int(round(float(tracks[f"{cam_name}_v_px"][row, fi])))
                            color = (255, 0, 0)
                            if cv2 is not None:
                                cv2.circle(marked, (u, v), 6, color, 2)
                            else:
                                marked[max(0, v - 2) : v + 3, max(0, u - 2) : u + 3] = color
                    out_path = overlay_dir / "overlays" / variant / f"{cam_name}_f{frame_id:05d}.png"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    imageio.imwrite(out_path, marked)
                    overlay_written.append(str(out_path))
            finally:
                reader.close()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "git_revision": git_revision(),
        "f0_hz": float(getattr(args, "f0", 5.690745121784875)),
        "time_base": "physical_seconds (capture frame count over fps)",
        "population_count": int(n),
        "suspect_count": int(suspects.size),
        "selection": {
            "top_harmonic": int(getattr(args, "top_harmonic", 50)),
            "top_excursion": int(getattr(args, "top_excursion", 50)),
            "extra_indices": extra,
        },
        "provenance_status": {
            "parent_creation": "unrecoverable_from_historical_checkpoint",
            "direct_evidence_membership": "not_available_in_historical_checkpoint",
            "occlusion": "not_computed_visible_means_in_frame_with_positive_depth",
        },
        "suspects": records,
        "camera_summary": per_camera_summary,
        "overlay_frames": overlay_written,
    }
    out_base.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_base.with_suffix(".json")
    with tempfile.NamedTemporaryFile(
        dir=out_base.parent, prefix=".w9-", suffix=".json", mode="w", encoding="utf-8", delete=False
    ) as handle:
        json.dump(payload, handle, indent=2)
        temp_json = handle.name
    os.replace(temp_json, json_path)

    npz_path = out_base.with_suffix(".npz")
    npz_payload: dict[str, np.ndarray] = {
        "suspect_indices": suspects,
        "physical_times_s": times,
    }
    for branch, traj in branches.items():
        suspect_traj = traj[suspects]
        if suspect_traj.ndim == 2:  # canonical positions (S,3) -> static (S,1,3)
            suspect_traj = suspect_traj[:, None, :]
        npz_payload[f"traj_{branch}_suspects_m"] = suspect_traj.astype(np.float32)
    npz_payload.update(tracks)
    with tempfile.NamedTemporaryFile(dir=out_base.parent, prefix=".w9-", suffix=".npz", delete=False) as handle:
        temp_npz = handle.name
        np.savez(handle, **npz_payload)
    os.replace(temp_npz, npz_path)
    print(f"[w9-suspects] wrote {json_path} and {npz_path}")


if __name__ == "__main__":
    main()
