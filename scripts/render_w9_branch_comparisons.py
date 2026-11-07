#!/usr/bin/env python3
"""Render W9 branch-ablation and diagnostic-filtered comparisons per camera.

Diagnostic-only renderer for W9 (T57). It renders the SAME loaded checkpoint
through the SAME shared deformation dispatch as training, once per motion
branch (canonical / hexplane_only / component_only / combined) and, on the
combined branch, with labeled diagnostic opacity/excursion filters. Every
variant uses identical cameras and identical physical timestamps, and every
video is written at the exact capture frame rate. Nothing is trained and no
baseline artifact is modified; filtered variants are diagnostics, never
production renders.

The high-displacement filter reuses the exported W9 branch trajectories so the
rendered population is tied to the evaluated artifact (traceability).

Example (inside the CUDA environment):
    python scripts/render_w9_branch_comparisons.py \
        --model_path runs/<run_id>/train_out \
        --configs runs/<run_id>/render_default_arguments_bridge.py \
        --offsets data/multipleview/<scene>/offsets.json \
        --out runs/w9_branch_exports/<run_id>/renders
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA_VERSION = "w9.branch_renders.v1"
REPO_ROOT = Path(__file__).resolve().parent.parent
BRANCHES = ("canonical", "hexplane_only", "component_only", "combined")
FILTERS = ("none", "opacity", "excursion")
# Pre-activation opacity floor: sigmoid(-15) ~= 3e-7, visually identical to 0.
_OPACITY_DROP_PREACTIVATION = -15.0


def compute_mean_anchored_excursion_mm(traj_m: np.ndarray) -> np.ndarray:
    """Per-Gaussian mean-anchored total excursion in mm (W8 definition).

    traj_m: (N, T, 3) positions in meters. Returns (N,) with
    max_t ||x[t] - mean_t x|| in millimeters.
    """

    traj = np.asarray(traj_m, dtype=np.float64)
    if traj.ndim != 3 or traj.shape[2] != 3:
        raise ValueError(f"traj_m must have shape (N,T,3), got {traj.shape}")
    anchored = traj - traj.mean(axis=1, keepdims=True)
    return np.linalg.norm(anchored, axis=2).max(axis=1) * 1000.0


def select_diagnostic_indices(
    opacity: np.ndarray,
    component_excursion_mm: np.ndarray,
    *,
    filter_name: str,
    opacity_min: float = 0.1,
    excursion_max_mm: float = 33.37,
) -> np.ndarray:
    """Boolean keep-mask (True = render) for a labeled diagnostic filter.

    "none" keeps everything; "opacity" drops activated opacity < opacity_min;
    "excursion" drops Gaussians whose component-only mean-anchored excursion
    exceeds excursion_max_mm. Both arrays must cover the full population N.
    """

    opacity = np.asarray(opacity, dtype=np.float64).reshape(-1)
    excursion = np.asarray(component_excursion_mm, dtype=np.float64).reshape(-1)
    if opacity.shape != excursion.shape:
        raise ValueError("opacity and component_excursion_mm must match the population")
    if filter_name == "none":
        return np.ones(opacity.shape[0], dtype=bool)
    if filter_name == "opacity":
        return opacity >= float(opacity_min)
    if filter_name == "excursion":
        return excursion <= float(excursion_max_mm)
    raise ValueError(f"Unknown diagnostic filter: {filter_name!r}")


def group_indices(
    camera_names: Sequence[str], frame_indices: Sequence[int]
) -> "dict[str, list[int]]":
    """Group dataset indices by camera name, sorted by frame index (lazy views).

    Unlike group_camera_views this never materializes Camera objects, so the
    2610-frame multipleview capture stays memory-bounded.
    """

    if len(camera_names) != len(frame_indices):
        raise ValueError("camera_names and frame_indices must have equal length")
    grouped: dict[str, list[tuple[int, int]]] = {}
    for index, (cam_name, frame_idx) in enumerate(zip(camera_names, frame_indices)):
        grouped.setdefault(str(cam_name), []).append((int(frame_idx), index))
    return {
        cam_name: [idx for _, idx in sorted(entries)]
        for cam_name, entries in sorted(grouped.items())
    }


def group_camera_views(
    views: Sequence[Any],
) -> "dict[str, list[tuple[int, Any]]]":
    """Group loaded Camera objects by cam_name, each sorted by frame_idx.

    Returns {cam_name: [(dataset_index, view), ...]} preserving input order
    within a camera after the frame_idx sort.
    """

    grouped: dict[str, list[tuple[int, Any]]] = {}
    for index, view in enumerate(views):
        cam_name = getattr(view, "cam_name", None)
        if cam_name is None:
            raise ValueError(
                f"Camera at index {index} has no cam_name; "
                "branch renders require the multipleview per-camera attribution"
            )
        grouped.setdefault(str(cam_name), []).append((index, view))
    for cam_name in grouped:
        grouped[cam_name].sort(key=lambda item: (getattr(item[1], "frame_idx", None) or 0))
    return dict(sorted(grouped.items()))


def plan_variants(
    branches: Sequence[str],
    filters: Sequence[str],
) -> list[tuple[str, str, str]]:
    """[(variant_name, branch, filter_name)]; filters apply to combined only."""

    plan: list[tuple[str, str, str]] = []
    for branch in branches:
        if branch not in BRANCHES:
            raise ValueError(f"Unknown branch: {branch!r}")
        plan.append((branch, branch, "none"))
    for filter_name in filters:
        if filter_name == "none":
            continue
        if filter_name not in FILTERS:
            raise ValueError(f"Unknown diagnostic filter: {filter_name!r}")
        plan.append((f"combined__drop_{filter_name}", "combined", filter_name))
    return plan


def build_manifest(
    *,
    run_id: str,
    git_revision: str,
    model_path: str,
    checkpoint_iteration: int,
    hashes: Mapping[str, str],
    variants: Sequence[tuple[str, str, str]],
    cameras: Mapping[str, int],
    fps: float,
    frame_count: int,
    time_base: str,
    filter_thresholds: Mapping[str, float],
    branch_export_path: str,
    notes: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "git_revision": git_revision,
        "model_path": model_path,
        "checkpoint_iteration": checkpoint_iteration,
        "artifact_sha256": dict(hashes),
        "variants": [
            {"name": name, "branch": branch, "filter": filter_name}
            for name, branch, filter_name in variants
        ],
        "cameras": dict(cameras),
        "fps": fps,
        "frame_count": frame_count,
        "time_base": time_base,
        "filter_thresholds": dict(filter_thresholds),
        "branch_export": branch_export_path,
        "diagnostic_only": True,
        "notes": notes,
    }


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _default_out(model_path: Path) -> Path:
    run_id = model_path.parent.name if model_path.name == "train_out" else model_path.name
    return REPO_ROOT / "runs" / "w9_branch_exports" / run_id / "renders"


def main() -> None:
    from argparse import ArgumentParser

    from export_w9_branch_trajectories import resolve_capture_timing, sha256_file

    from arguments import ModelHiddenParams, ModelParams, PipelineParams, get_combined_args
    from gaussian_renderer import GaussianModel, render
    from scene import Scene
    from utils.general_utils import safe_state

    parser = ArgumentParser(description=__doc__)
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--configs", type=str)
    parser.add_argument("--offsets", type=str, default="")
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--frame-count", type=int, default=None)
    parser.add_argument("--n-times", type=int, default=None)
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument("--out", type=str, default="")
    parser.add_argument(
        "--branches",
        type=str,
        default=",".join(BRANCHES),
        help="Comma-separated branch subset to render unfiltered.",
    )
    parser.add_argument(
        "--filters",
        type=str,
        default="opacity,excursion",
        help="Comma-separated diagnostic filters on the combined branch ('none' for off).",
    )
    parser.add_argument("--opacity-min", type=float, default=0.1)
    parser.add_argument("--excursion-max-mm", type=float, default=33.37)
    parser.add_argument("--cameras", type=str, default="", help="Comma-separated cam subset.")
    parser.add_argument(
        "--max-frames-per-camera",
        type=int,
        default=None,
        help="Limit frames per camera (smoke tests); timestamps stay capture-spaced.",
    )
    parser.add_argument("--branch-export", type=str, default="")
    parser.add_argument("--overwrite", action="store_true")
    args = get_combined_args(parser)
    if args.configs:
        import mmengine
        from utils.params_utils import merge_hparams

        config = mmengine.Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    safe_state(True)

    dataset = model.extract(args)
    pipe = pipeline.extract(args)
    model_path = Path(dataset.model_path).resolve()
    run_id = getattr(args, "run_id", "") or model_path.parent.name
    out_value = getattr(args, "out", "")
    out_root = Path(out_value) if out_value else _default_out(model_path)
    out_root = out_root.resolve()

    offsets_value = getattr(args, "offsets", "")
    offsets_path = Path(offsets_value) if offsets_value else Path(dataset.source_path) / "offsets.json"
    explicit_clock = getattr(args, "fps", None) is not None and getattr(args, "frame_count", None) is not None
    if not offsets_path.exists() and explicit_clock:
        offsets_path = None
    timing = resolve_capture_timing(
        offsets_path,
        fps=getattr(args, "fps", None),
        frame_count=getattr(args, "frame_count", None),
        n_times=getattr(args, "n_times", None),
    )

    gaussians = GaussianModel(dataset.sh_degree, hyperparam.extract(args))
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    iteration = int(scene.loaded_iter)
    cam_type = scene.dataset_type
    if cam_type != "MultipleView":
        raise ValueError(f"W9 branch renders target the multipleview dataset, got {cam_type!r}")
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    import torch

    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    checkpoint_dir = model_path / "point_cloud" / f"iteration_{iteration}"
    ply_path = checkpoint_dir / "point_cloud.ply"
    n = int(gaussians.get_xyz.shape[0])
    print(f"[w9-render] loaded {n} Gaussians from {model_path} (iteration {iteration})")

    # Tie the excursion filter to the exported branch artifact.
    export_value = getattr(args, "branch_export", "")
    branch_export = (
        Path(export_value)
        if export_value
        else REPO_ROOT / "runs" / "w9_branch_exports" / run_id / "branch_trajectories.npz"
    )
    if not branch_export.is_file():
        raise FileNotFoundError(
            f"W9 branch export required for the excursion filter: {branch_export}. "
            "Run scripts/export_w9_branch_trajectories.py first."
        )
    with np.load(branch_export) as export:
        if "gaussian_indices" in export:
            export_order = np.asarray(export["gaussian_indices"]).reshape(-1)
            if export_order.shape[0] != n or not np.array_equal(export_order, np.arange(n)):
                raise ValueError("Branch export population/order does not match the loaded checkpoint")
        traj_component = np.asarray(export["traj_component_only"], dtype=np.float32)
    excursion_mm = compute_mean_anchored_excursion_mm(traj_component)
    activated_opacity = gaussians.get_opacity.detach().cpu().numpy().reshape(-1)

    # Group dataset indices WITHOUT materializing Camera objects: each
    # multipleview __getitem__ loads a full-resolution image tensor, so
    # materializing all 2610 views exhausts host RAM (getTrainCameras() is a
    # lazy FourDGSdataset wrapper; the render.py path iterates it the same way).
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
    if not grouped:
        raise ValueError("No cameras selected for W9 branch renders")

    branches = [b.strip() for b in getattr(args, "branches", "").split(",") if b.strip()]
    filters = [f.strip() for f in getattr(args, "filters", "").split(",") if f.strip()]
    variants = plan_variants(branches, filters)
    max_frames = getattr(args, "max_frames_per_camera", None)

    hashes = {
        "point_cloud": sha256_file(ply_path),
        "offsets": timing.offsets_sha256 or "",
        "branch_trajectories": sha256_file(branch_export),
    }
    for name in ("deformation.pth", "motion_components.pth"):
        candidate = checkpoint_dir / name
        if candidate.is_file():
            hashes[name] = sha256_file(candidate)

    existing = [v for v, _, _ in variants if (out_root / v).exists()]
    if existing and not getattr(args, "overwrite", False):
        raise FileExistsError(
            f"W9 render variants already exist; pass --overwrite explicitly: {existing}"
        )

    import imageio

    to8b = lambda x: (255 * np.clip(x.cpu().numpy(), 0, 1)).astype(np.uint8)
    camera_frame_counts: dict[str, int] = {
        cam_name: (len(indices) if max_frames is None else min(len(indices), int(max_frames)))
        for cam_name, indices in grouped.items()
    }

    for variant_name, branch, filter_name in variants:
        keep_mask = select_diagnostic_indices(
            activated_opacity,
            excursion_mm,
            filter_name=filter_name,
            opacity_min=float(getattr(args, "opacity_min", 0.1)),
            excursion_max_mm=float(getattr(args, "excursion_max_mm", 33.37)),
        )
        dropped = int((~keep_mask).sum())
        variant_dir = out_root / variant_name
        variant_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[w9-render] variant={variant_name} branch={branch} filter={filter_name} "
            f"(dropped {dropped}/{n} Gaussians)"
        )

        original_opacity = gaussians._opacity.clone()
        try:
            if filter_name != "none":
                drop_idx = torch.from_numpy(np.flatnonzero(~keep_mask)).to(original_opacity.device)
                gaussians._opacity[drop_idx] = _OPACITY_DROP_PREACTIVATION
            for cam_name, indices in grouped.items():
                if max_frames is not None:
                    indices = indices[: int(max_frames)]
                video_path = variant_dir / f"{cam_name}.mp4"
                temporary = video_path.with_suffix(".tmp.mp4")
                # macro_block_size=1 keeps frames pixel-faithful (3200x1800 is not
                # macro-block divisible; the default would pad to 1808 rows).
                writer = imageio.get_writer(temporary, fps=timing.fps, macro_block_size=1)
                try:
                    for ds_index in indices:
                        view = train_cameras[ds_index]
                        with torch.no_grad():
                            rendering = render(
                                view,
                                gaussians,
                                pipe,
                                background,
                                cam_type=cam_type,
                                motion_branch=branch,
                            )["render"]
                        del view
                        writer.append_data(to8b(rendering).transpose(1, 2, 0))
                finally:
                    writer.close()
                os.replace(temporary, video_path)
                print(f"[w9-render] wrote {video_path} ({len(indices)} frames @ {timing.fps} fps)")
        finally:
            gaussians._opacity = original_opacity

    manifest = build_manifest(
        run_id=run_id,
        git_revision=git_revision(),
        model_path=str(model_path),
        checkpoint_iteration=iteration,
        hashes=hashes,
        variants=variants,
        cameras=camera_frame_counts,
        fps=timing.fps,
        frame_count=int(timing.frame_count),
        time_base="normalized_capture_duration; per-camera offsets applied by the loader",
        filter_thresholds={
            "opacity_min": float(getattr(args, "opacity_min", 0.1)),
            "excursion_max_mm": float(getattr(args, "excursion_max_mm", 33.37)),
        },
        branch_export_path=str(branch_export.resolve()),
        notes=(
            "Diagnostic-only renders. Filters are labeled ablations on the combined branch; "
            "full-scene unfiltered results are the 'combined' variant. Videos use the exact "
            "capture fps; never infer physical timing from MP4 metadata."
        ),
    )
    manifest_path = out_root / "manifest.json"
    with tempfile.NamedTemporaryFile(
        dir=out_root, prefix=".w9-", suffix=".json", mode="w", encoding="utf-8", delete=False
    ) as handle:
        json.dump(manifest, handle, indent=2)
        temporary_name = handle.name
    os.replace(temporary_name, manifest_path)
    print(f"[w9-render] wrote {manifest_path}")


if __name__ == "__main__":
    main()
