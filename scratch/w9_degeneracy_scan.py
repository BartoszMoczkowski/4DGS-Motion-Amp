#!/usr/bin/env python3
"""One-off W9 scan: per-run checkpoint degeneracy stats (scale/visibility)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/scripts")
sys.path.insert(0, "/workspace/core")

from export_w9_suspect_footprints import project_points
from render_w9_branch_comparisons import group_indices

LOG = open("/workspace/scratch/w9_degeneracy_out.jsonl", "w", buffering=1)

RUNS = [
    "turbine_r1_missing_6_w1_e1b-5a361a54",
    "turbine_r1_missing_6_w3_e2-fda6282c",
    "turbine_r1_missing_6_w3_e2_residual_l2-10e6ad8b",
    "turbine_r1_missing_6_w4_e3_active_unstable-625cdb58",
    "turbine_r1_missing_6_w4_e3-9b471697",
]


def analyze(run_id: str) -> dict:
    from arguments import ModelHiddenParams, ModelParams, PipelineParams, get_combined_args
    from gaussian_renderer import GaussianModel
    from scene import Scene
    from utils.general_utils import safe_state

    bridge = f"runs/{run_id}/render_default_arguments_bridge.py"
    sys.argv = [
        "w9_degeneracy_scan.py",
        "--model_path", f"runs/{run_id}/train_out",
        "--configs", bridge,
    ]
    from argparse import ArgumentParser

    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--configs", type=str)
    args = get_combined_args(parser)
    if args.configs:
        import mmengine
        from utils.params_utils import merge_hparams
        args = merge_hparams(args, mmengine.Config.fromfile(args.configs))
    safe_state(True)

    dataset = model.extract(args)
    gaussians = GaussianModel(dataset.sh_degree, hyperparam.extract(args))
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    import torch

    with torch.no_grad():
        xyz = gaussians.get_xyz.detach().cpu().numpy().astype(np.float64)
        scale = gaussians.get_scaling.detach().cpu().numpy().astype(np.float64)
        opacity = gaussians.get_opacity.detach().cpu().numpy().reshape(-1)
    n = xyz.shape[0]
    smax = scale.max(axis=1)

    train_cameras = scene.getTrainCameras()
    base = getattr(train_cameras, "dataset", train_cameras)
    names = [str(v) for v in base.image_cam_names]
    fids = [int(v) for v in base.image_frame_indices] if hasattr(base, "image_frame_indices") else list(range(len(names)))
    grouped = group_indices(names, fids)

    in_any = np.zeros(n, dtype=bool)
    per_cam = {}
    for cam_name in sorted(grouped):
        view0 = train_cameras[grouped[cam_name][0]]
        proj = project_points(
            xyz, view0.world_view_transform, view0.full_proj_transform,
            width=int(view0.image_width), height=int(view0.image_height),
            fovx_rad=float(view0.FoVx),
        )
        del view0
        in_any |= proj["in_frame"]
        per_cam[cam_name] = int(proj["in_frame"].sum())

    inview_scale = smax[in_any]
    off_scale = smax[~in_any]
    record = {
        "run_id": run_id,
        "iteration": int(scene.loaded_iter),
        "population": int(n),
        "in_any_camera": int(in_any.sum()),
        "per_camera_in_frame": per_cam,
        "scale_max_axis_m": {
            "in_view": {p: float(np.percentile(inview_scale, p)) for p in (50, 90, 99)},
            "off_scene": {p: float(np.percentile(off_scale, p)) for p in (50, 90, 99)},
            "off_scene_max": float(off_scale.max()),
        },
        "off_scene_count_scale_gt_0.1m": int((off_scale > 0.1).sum()),
        "off_scene_opacity_p50": float(np.median(opacity[~in_any])) if (~in_any).any() else None,
        "radius_from_origin_m": {
            "in_view_p50": float(np.percentile(np.linalg.norm(xyz[in_any], axis=1), 50)) if in_any.any() else None,
            "off_scene_p99": float(np.percentile(np.linalg.norm(xyz[~in_any], axis=1), 99)),
        },
    }
    return record


def main():
    for run_id in RUNS:
        try:
            record = analyze(run_id)
        except Exception as exc:  # noqa: BLE001 - one-off diagnostic
            record = {"run_id": run_id, "error": repr(exc)}
        LOG.write(json.dumps(record) + "\n")
        LOG.flush()


if __name__ == "__main__":
    main()
