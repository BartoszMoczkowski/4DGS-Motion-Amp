#!/usr/bin/env python3
"""One-off W9 sanity check: project COLMAP sparse points vs checkpoint points."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/scripts")
sys.path.insert(0, "/workspace/core")

LOG = open("/workspace/scratch/w9_check_out.txt", "w", buffering=1)


def log(msg, **kwargs):
    LOG.write(msg + "\n")
    LOG.flush()

from arguments import ModelHiddenParams, ModelParams, PipelineParams, get_combined_args
from export_w9_suspect_footprints import project_points
from gaussian_renderer import GaussianModel
from render_w9_branch_comparisons import group_indices
from scene import Scene
from utils.general_utils import safe_state


def read_ply_xyz(path):
    from scene.dataset_readers import fetchPly
    return np.asarray(fetchPly(str(path)).points, dtype=np.float64)


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--configs", type=str)
    parser.add_argument("--branch-export", type=str, required=True)
    args = get_combined_args(parser)
    if args.configs:
        import mmengine
        from utils.params_utils import merge_hparams
        args = merge_hparams(args, mmengine.Config.fromfile(args.configs))
    safe_state(True)

    dataset = model.extract(args)
    log("start"); sparse = read_ply_xyz(Path(dataset.source_path) / "points3D_multipleview.ply")
    with np.load(args.branch_export) as export:
        canon = np.asarray(export["canonical_xyz"], dtype=np.float64)

    log("sparse loaded: %d" % len(sparse)); gaussians = GaussianModel(dataset.sh_degree, hyperparam.extract(args))
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    log("scene loaded"); train_cameras = scene.getTrainCameras()
    base = getattr(train_cameras, "dataset", train_cameras)
    names = [str(v) for v in base.image_cam_names]
    fids = [int(v) for v in base.image_frame_indices] if hasattr(base, "image_frame_indices") else list(range(len(names)))
    grouped = group_indices(names, fids)

    cam_centers = []
    for cam_name in sorted(grouped):
        view0 = train_cameras[grouped[cam_name][0]]
        wvt = view0.world_view_transform.double().cpu().numpy()
        center = np.linalg.inv(wvt)[:3, 3]
        cam_centers.append(center)
        focal = view0.image_width / (2 * np.tan(float(view0.FoVx) / 2))
        out = {}
        for label, pts in (("sparse", sparse), ("checkpoint", canon)):
            proj = project_points(
                pts, view0.world_view_transform, view0.full_proj_transform,
                width=int(view0.image_width), height=int(view0.image_height),
                fovx_rad=float(view0.FoVx),
            )
            out[label] = int(proj["in_frame"].sum())
        log(
            f"[check] {cam_name} center={center.round(2).tolist()} focal_px={focal:.0f} "
            f"FoVx_deg={np.degrees(float(view0.FoVx)):.1f} sparse_in_frame={out['sparse']}/{len(sparse)} "
            f"checkpoint_in_frame={out['checkpoint']}/{len(canon)}",
            flush=True,
        )
        del view0
    centers = np.stack(cam_centers)
    log("[check] camera center spread min/max:", centers.min(axis=0).round(2).tolist(), centers.max(axis=0).round(2).tolist(), flush=True)
    log("[check] sparse cloud bounds:", sparse.min(axis=0).round(2).tolist(), sparse.max(axis=0).round(2).tolist(), flush=True)


if __name__ == "__main__":
    main()
