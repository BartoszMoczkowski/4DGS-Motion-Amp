#!/usr/bin/env python3
"""Export full-population canonical visibility across all cameras (W9 forensics).

Projects every Gaussian's canonical position into every camera once and records
in-frame/positive-depth flags plus pixel coordinates. This separates the
full-population W8 metrics (which include far off-scene floaters invisible in
every view) from the in-view population that can actually contribute to renders
and photometric gradients. Occlusion is NOT computed; "visible" means
in-frame with positive depth at the canonical position.

Example (inside the CUDA environment):
    python scripts/export_w9_canonical_visibility.py \
        --model_path runs/<run_id>/train_out \
        --configs runs/<run_id>/render_default_arguments_bridge.py \
        --branch-export runs/w9_branch_exports/<run_id>/branch_trajectories.npz \
        --out runs/w9_branch_exports/<run_id>/canonical_visibility.npz
"""

from __future__ import annotations

from pathlib import Path
import os
import tempfile
from typing import Any

import numpy as np


SCHEMA_VERSION = "w9.canonical_visibility.v1"
REPO_ROOT = Path(__file__).resolve().parent.parent


def visibility_from_projections(in_frame: np.ndarray) -> dict[str, Any]:
    """Summarize per-camera in-frame flags of shape (N_cameras, N_points)."""

    flags = np.asarray(in_frame, dtype=bool)
    if flags.ndim != 2:
        raise ValueError("in_frame must have shape (N_cameras, N_points)")
    any_view = flags.any(axis=0)
    return {
        "in_any_camera": any_view,
        "camera_count": flags.sum(axis=0).astype(np.int16),
        "per_camera_visible_points": flags.sum(axis=1).astype(np.int64),
        "population": int(flags.shape[1]),
        "n_cameras": int(flags.shape[0]),
    }


def main() -> None:
    from argparse import ArgumentParser

    from arguments import ModelHiddenParams, ModelParams, PipelineParams, get_combined_args
    from export_w9_suspect_footprints import project_points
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
    parser.add_argument("--branch-export", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = get_combined_args(parser)
    if args.configs:
        import mmengine
        from utils.params_utils import merge_hparams

        config = mmengine.Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    safe_state(True)

    dataset = model.extract(args)
    with np.load(Path(getattr(args, "branch_export")).resolve()) as export:
        canonical = np.asarray(export["canonical_xyz"], dtype=np.float64)
        ids = np.asarray(export["gaussian_ids"]).reshape(-1)
    n = canonical.shape[0]

    gaussians = GaussianModel(dataset.sh_degree, hyperparam.extract(args))
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    if scene.dataset_type != "MultipleView":
        raise ValueError(f"W9 visibility export targets the multipleview dataset, got {scene.dataset_type!r}")
    train_cameras = scene.getTrainCameras()
    base_dataset = getattr(train_cameras, "dataset", train_cameras)
    names = [str(v) for v in base_dataset.image_cam_names]
    frame_ids = (
        [int(v) for v in base_dataset.image_frame_indices]
        if hasattr(base_dataset, "image_frame_indices")
        else list(range(len(names)))
    )
    grouped = group_indices(names, frame_ids)

    cam_names = sorted(grouped)
    in_frame = np.empty((len(cam_names), n), dtype=bool)
    u_px = np.empty((len(cam_names), n), dtype=np.float32)
    v_px = np.empty((len(cam_names), n), dtype=np.float32)
    depth_m = np.empty((len(cam_names), n), dtype=np.float32)
    for cam_pos, cam_name in enumerate(cam_names):
        view0 = train_cameras[grouped[cam_name][0]]
        proj = project_points(
            canonical,
            view0.world_view_transform,
            view0.full_proj_transform,
            width=int(view0.image_width),
            height=int(view0.image_height),
            fovx_rad=float(view0.FoVx),
        )
        del view0
        in_frame[cam_pos] = proj["in_frame"]
        u_px[cam_pos] = proj["u_px"].astype(np.float32)
        v_px[cam_pos] = proj["v_px"].astype(np.float32)
        depth_m[cam_pos] = proj["depth_m"].astype(np.float32)
        print(f"[w9-vis] {cam_name}: {int(in_frame[cam_pos].sum())}/{n} canonical points in frame")

    summary = visibility_from_projections(in_frame)
    out = Path(getattr(args, "out")).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "gaussian_ids": ids,
        "gaussian_indices": np.arange(n, dtype=np.int64),
        "camera_names": np.asarray(cam_names),
        "in_frame_canonical": in_frame,
        "u_px_canonical": u_px,
        "v_px_canonical": v_px,
        "depth_m_canonical": depth_m,
        "in_any_camera": summary["in_any_camera"],
        "camera_count_per_point": summary["camera_count"],
        "occlusion": np.asarray("not_computed_in_frame_with_positive_depth"),
    }
    with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".w9-", suffix=".npz", delete=False) as handle:
        temp_name = handle.name
        np.savez(handle, **payload)
    os.replace(temp_name, out)
    print(
        f"[w9-vis] wrote {out}; {int(summary['in_any_camera'].sum())}/{n} canonical points "
        f"in at least one camera"
    )


if __name__ == "__main__":
    main()
