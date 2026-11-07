#!/usr/bin/env python3
"""One-off W9 ablation: render cam01 frames with/without the 88 monster Gaussians."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/scripts")
sys.path.insert(0, "/workspace/core")

OUT = Path("/workspace/scratch/w9_monster_ablation")
OUT.mkdir(parents=True, exist_ok=True)

import imageio
import torch
from arguments import ModelHiddenParams, ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from render_w9_branch_comparisons import group_indices
from scene import Scene
from utils.general_utils import safe_state


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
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
    pipe = pipeline.extract(args)
    gaussians = GaussianModel(dataset.sh_degree, hyperparam.extract(args))
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    cam_type = scene.dataset_type
    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

    with torch.no_grad():
        smax = gaussians.get_scaling.max(dim=1).values
    monster = (smax > 5.0).cpu()
    print(f"monsters: {int(monster.sum())}", flush=True)

    with np.load("/workspace/runs/w9_branch_exports/turbine_r1_missing_6_w4_e3-9b471697/branch_trajectories.npz") as bt:
        order = np.asarray(bt["gaussian_indices"]).reshape(-1)
        n = order.shape[0]
    assert n == int(gaussians.get_xyz.shape[0])

    train_cameras = scene.getTrainCameras()
    base = getattr(train_cameras, "dataset", train_cameras)
    names = [str(v) for v in base.image_cam_names]
    fids = [int(v) for v in base.image_frame_indices] if hasattr(base, "image_frame_indices") else list(range(len(names)))
    grouped = group_indices(names, fids)
    cam01_indices = grouped["cam01"][:3]

    to8b = lambda x: (255 * np.clip(x.cpu().numpy(), 0, 1)).astype(np.uint8)
    original = gaussians._opacity.clone()

    modes = {
        "full": None,
        "no_monsters": ~monster,
        "monsters_only": monster,
    }
    try:
        for mode_name, keep in modes.items():
            if keep is None:
                gaussians._opacity = original.clone()
            else:
                masked = original.clone()
                masked[~keep.to(original.device)] = -15.0
                gaussians._opacity = masked
            for ds_index in cam01_indices:
                view = train_cameras[ds_index]
                with torch.no_grad():
                    img = render(view, gaussians, pipe, bg, cam_type=cam_type, motion_branch="combined")["render"]
                frame = to8b(img).transpose(1, 2, 0)
                out = OUT / f"{mode_name}_f{ds_index:05d}.png"
                imageio.imwrite(out, frame)
                del view
                print(f"wrote {out}", flush=True)
    finally:
        gaussians._opacity = original


if __name__ == "__main__":
    main()
