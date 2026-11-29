"""Fit native deformation directly to known W11 trajectories, without rendering."""

from __future__ import annotations

import argparse
import json
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from . import DATA_ROOT, RUNS_ROOT
from .evaluate import camera_times, compute_recovery, load_metadata


def mlp_network_class():
    from scene.deformation import Deformation, deform_network, initialize_weights

    class QueryMLPDeformation(Deformation):
        def query_time(self, rays_pts_emb, scales_emb, rotations_emb, time_feature, time_emb):
            hidden = torch.cat([rays_pts_emb[:, :3], time_emb[:, :1]], dim=-1)
            return self.feature_out(hidden)

    class QueryMLPNetwork(deform_network):
        def __init__(self, args):
            super().__init__(args)
            self.deformation_net = QueryMLPDeformation(
                W=args.net_width,
                D=args.defor_depth,
                input_ch=3 + 3 * args.posebase_pe * 2,
                grid_pe=args.grid_pe,
                input_ch_time=args.timenet_output,
                args=args,
            )
            self.apply(initialize_weights)

    return QueryMLPNetwork


def hidden_args(no_grid: bool):
    from arguments import ModelHiddenParams

    parser = ArgumentParser()
    group = ModelHiddenParams(parser)
    args = group.extract(parser.parse_args([]))
    args.net_width = 128
    args.defor_depth = 0
    args.kplanes_config = {
        "grid_dimensions": 2,
        "input_coordinate_dim": 4,
        "output_coordinate_dim": 16,
        "resolution": [64, 64, 64, 150],
    }
    args.multires = [1, 2]
    args.no_grid = no_grid
    args.no_dx = False
    args.no_ds = True
    args.no_dr = True
    args.no_do = True
    args.no_dshs = True
    args.empty_voxel = False
    args.static_mlp = False
    return args


def _forward_points(model, points, times, chunk_size=8192):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(points), chunk_size):
            xyz = points[start : start + chunk_size]
            count = len(xyz)
            scales = torch.zeros((count, 3), device=xyz.device)
            rotations = torch.zeros((count, 4), device=xyz.device)
            rotations[:, 0] = 1.0
            opacity = torch.ones((count, 1), device=xyz.device)
            shs = torch.zeros((count, 16, 3), device=xyz.device)
            time_values = times.expand(count, 1)
            deformed = model(xyz, scales, rotations, opacity, shs, time_values)[0]
            outputs.append(deformed)
    return torch.cat(outputs)


def evaluate_reference(model, points, normalized_times, physical_times, masks, motion, scale):
    trajectory = []
    for normalized in normalized_times:
        time_tensor = torch.full((1, 1), float(normalized), device=points.device)
        trajectory.append(_forward_points(model, points, time_tensor).cpu().numpy())
    trajectory = np.stack(trajectory, axis=1)
    metrics = compute_recovery(trajectory, physical_times, masks, motion, scale)
    return trajectory, metrics


def run(args) -> dict:
    from scene.deformation import deform_network

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    scene = args.scene
    output = args.out
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty oracle output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    motion, _, scale = load_metadata(scene)
    segmentation = np.load(scene / "gt_segmentation.npz")
    all_points = segmentation["points"].astype(np.float32)
    labels = segmentation["labels"]
    housing = all_points[labels == 1]
    static_all = all_points[labels == 0]
    rng = np.random.default_rng(args.seed)
    static_indices = rng.choice(len(static_all), size=min(args.static_points, len(static_all)), replace=False)
    static = static_all[static_indices]
    canonical = np.concatenate([housing, static], axis=0)
    masks = {
        "housing": np.arange(len(canonical)) < len(housing),
        "static": np.arange(len(canonical)) >= len(housing),
    }
    points = torch.as_tensor(canonical, device="cuda")
    housing_membership_all = torch.as_tensor(masks["housing"], dtype=torch.float32, device="cuda")[:, None]
    times = camera_times(scene, image_length=164 if args.normalization == "full" else None)
    normalized = torch.as_tensor(times["normalized"].reshape(-1), dtype=torch.float32, device="cuda")
    physical = times["physical"].reshape(-1)
    displacement = (
        float(motion["amplitude_3d_m"])
        * scale
        * np.sin(2 * np.pi * float(motion["frequency_hz"]) * physical + np.radians(float(motion.get("phase_deg", 0.0))))
    )[:, None] * np.asarray(motion["axis"], dtype=np.float64)[None, :]
    displacement = torch.as_tensor(displacement, dtype=torch.float32, device="cuda")

    model_args = hidden_args(args.variant == "mlp")
    network_class = mlp_network_class() if args.variant == "mlp" else deform_network
    model = network_class(model_args)
    model.deformation_net.set_aabb(all_points.max(axis=0), all_points.min(axis=0))
    model = model.cuda()
    optimizer = torch.optim.Adam(
        [
            {"params": model.get_mlp_parameters(), "lr": 0.00016},
            {"params": model.get_grid_parameters(), "lr": 0.0016},
        ],
        eps=1e-15,
    )

    history = []
    started = time.time()
    for iteration in range(1, args.iterations + 1):
        point_indices = torch.randint(0, len(points), (args.batch_size,), device="cuda")
        time_indices = torch.randint(0, len(normalized), (args.batch_size,), device="cuda")
        xyz = points[point_indices]
        count = len(xyz)
        scales = torch.zeros((count, 3), device="cuda")
        rotations = torch.zeros((count, 4), device="cuda")
        rotations[:, 0] = 1.0
        opacity = torch.ones((count, 1), device="cuda")
        shs = torch.zeros((count, 16, 3), device="cuda")
        selected_times = normalized[time_indices, None]
        prediction = model(xyz, scales, rotations, opacity, shs, selected_times)[0]
        target = xyz + displacement[time_indices] * housing_membership_all[point_indices]
        loss = torch.mean((prediction - target) ** 2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if iteration == 1 or iteration % args.eval_every == 0 or iteration == args.iterations:
            record = {
                "iteration": iteration,
                "loss": float(loss.detach().cpu()),
                "elapsed_s": time.time() - started,
            }
            history.append(record)
            print(json.dumps(record), flush=True)

    trajectory, metrics = evaluate_reference(
        model,
        points,
        times["reference_normalized"],
        times["reference_physical"],
        masks,
        motion,
        scale,
    )
    np.savez_compressed(
        output / "trajectories.npz",
        traj=trajectory,
        times=times["reference_normalized"],
        times_physical=times["reference_physical"],
        canonical_xyz=canonical,
        labels=masks["housing"].astype(np.int64),
    )
    torch.save(model.state_dict(), output / "deformation.pth")
    result = {
        "variant": args.variant,
        "normalization": args.normalization,
        "seed": args.seed,
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "housing_points": int(masks["housing"].sum()),
        "static_points": int(masks["static"].sum()),
        "metrics": metrics,
        "history": history,
        "elapsed_s": time.time() - started,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result | {"history": "omitted"}, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=DATA_ROOT / "w11_s1_v4_short20")
    parser.add_argument("--variant", choices=["hexplane", "mlp"], required=True)
    parser.add_argument("--normalization", choices=["short", "full"], default="short")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--static-points", type=int, default=3000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = RUNS_ROOT / f"direct_{args.variant}_{args.normalization}_seed{args.seed}"
    run(args)


if __name__ == "__main__":
    main()
