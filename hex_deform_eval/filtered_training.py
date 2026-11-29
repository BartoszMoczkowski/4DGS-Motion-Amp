"""Controlled end-to-end filtered-loss training without GT or trajectory supervision."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .filtered_loss import FILTER_ARMS, FilteredImageLoss
from .known_motion_oracle import make_scene
from .trajectory_supervision import corrected_time


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def restore_filtered_model(gaussians, model_parameters: tuple) -> None:
    (
        gaussians.active_sh_degree,
        gaussians._xyz,
        deformation_state,
        gaussians._deformation_table,
        gaussians._features_dc,
        gaussians._features_rest,
        gaussians._scaling,
        gaussians._rotation,
        gaussians._opacity,
        gaussians.max_radii2D,
        gaussians.xyz_gradient_accum,
        gaussians.denom,
        _,
        gaussians.spatial_lr_scale,
    ) = model_parameters
    gaussians._deformation.load_state_dict(deformation_state)


def compute_channel_scales(cameras, camera_indices: list[int], loss: FilteredImageLoss, maximum_images: int = 100) -> torch.Tensor:
    stride = max(1, int(np.ceil(len(camera_indices) / maximum_images)))
    total = torch.zeros((loss.channels(loss.arm), 1, 1), device="cuda", dtype=torch.float64)
    count = 0
    with torch.no_grad():
        for index in camera_indices[::stride]:
            camera = cameras[index]
            target = camera.original_image.cuda()[:3]
            transformed = loss.transform(target)
            total += transformed.abs().mean(dim=(0, 2, 3), dtype=torch.float64).reshape(-1, 1, 1)
            count += 1
            camera.original_image = torch.empty(0)
    return (total / max(count, 1)).float()


def export_motion(scene, gaussians, components, scene_path: Path, out: Path) -> None:
    offsets = json.loads((scene_path / "offsets.json").read_text(encoding="utf-8"))
    fps = float(offsets["fps"])
    frames = int(offsets["frame_count"])
    normalized = np.arange(frames, dtype=np.float64) / frames + 0.005 * fps / frames
    physical = np.arange(frames, dtype=np.float64) / fps + 0.005
    canonical = gaussians.get_xyz.detach()
    trajectories = []
    with torch.no_grad():
        for value in normalized:
            time_tensor = torch.full((len(canonical), 1), float(value), device="cuda")
            from scene.deformation_dispatch import dispatch_deformation
            positions = dispatch_deformation(
                pc=gaussians,
                means3D=canonical,
                scales=gaussians._scaling,
                rotations=gaussians._rotation,
                opacity=gaussians._opacity,
                shs=gaussians.get_features,
                time=time_tensor,
                stage="fine",
                motion_components=components,
                motion_branch="combined",
                iteration=None,
            )[0]
            trajectories.append(positions.cpu().numpy())
        responsibilities, null = components.get_responsibilities(gaussians)
    np.savez_compressed(
        out / "trajectories.npz",
        traj=np.stack(trajectories, axis=1),
        times=normalized,
        times_physical=physical,
        canonical_xyz=canonical.cpu().numpy(),
        opacity=gaussians.get_opacity.detach().cpu().numpy().reshape(-1),
        responsibilities=responsibilities.detach().cpu().numpy(),
        null_responsibility=null.detach().cpu().numpy(),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--load-iteration", type=int, required=True)
    parser.add_argument("--arm", choices=FILTER_ARMS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=6666)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--holdout-cameras", nargs="*", default=[])
    args = parser.parse_args()
    if args.out.exists():
        unexpected = [path for path in args.out.iterdir() if path.name not in {"train.log", "evaluation.log"}]
        if unexpected and not args.resume:
            raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    if args.resume and not (args.out / "training_checkpoint.pth").is_file():
        raise FileNotFoundError(f"No training checkpoint to resume in {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    scene, gaussians, optim, pipeline = make_scene(
        args.config, args.scene, args.model_path, args.load_iteration
    )
    gaussians.spatial_lr_scale = scene.cameras_extent
    gaussians.training_setup(optim)
    offsets = json.loads((args.scene / "offsets.json").read_text(encoding="utf-8"))
    fps = float(offsets["fps"])
    frames = int(offsets["frame_count"])

    from gaussian_renderer import render
    from scene.motion_components import FourierComponentTrajectory, MotionComponents

    trajectory = FourierComponentTrajectory(
        base_frequency_hz=5.690745121784875,
        fps=fps,
        image_length=frames,
        num_harmonics=1,
        learn_frequency=False,
        init_amplitude_m=0.001,
        max_amplitude_m=0.035,
    )
    components = MotionComponents(
        num_components=1,
        components=[trajectory],
        ramp_start_iter=0,
        ramp_end_iter=1,
        lambda_res_max=0.0,
    ).cuda()
    gaussians._motion_component_logits = torch.nn.Parameter(
        torch.full((gaussians.get_xyz.shape[0], 1), -2.0, device="cuda")
    )
    gaussians.motion_components = components
    loss_fn = FilteredImageLoss(args.arm).cuda()

    holdout = set(args.holdout_cameras)
    cameras = scene.getTrainCameras()
    camera_indices = [index for index in range(len(cameras)) if cameras.get_camera_name(index) not in holdout]
    if not camera_indices:
        raise ValueError("No training cameras remain after holdout")
    channel_scales = compute_channel_scales(cameras, camera_indices, loss_fn)
    loss_fn.set_channel_scales(channel_scales)
    first_iteration = 1
    history = []
    if args.resume:
        checkpoint = torch.load(args.out / "training_checkpoint.pth", map_location="cuda", weights_only=False)
        model_parameters, completed_iteration, history = checkpoint[:3]
        restore_filtered_model(gaussians, model_parameters)
        gaussians.spatial_lr_scale = scene.cameras_extent
        components.load_state_dict(torch.load(args.out / "motion_components.pth", map_location="cuda", weights_only=True))
        gaussians._motion_component_logits = torch.nn.Parameter(
            torch.load(args.out / "responsibilities.pth", map_location="cuda", weights_only=True)
        )
        first_iteration = completed_iteration + 1
        if len(checkpoint) > 3:
            random.setstate(checkpoint[3]["python"])
            np.random.set_state(checkpoint[3]["numpy"])
            torch.set_rng_state(checkpoint[3]["torch"].cpu())
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint[3]["cuda"]])
    optimizer = torch.optim.Adam([
        {"params": [trajectory.u_axis, trajectory.a_trans, trajectory.b_trans], "lr": 0.0001},
        {"params": [gaussians._motion_component_logits], "lr": 0.01},
    ])
    if args.resume and (args.out / "optimizer.pth").is_file():
        optimizer.load_state_dict(torch.load(args.out / "optimizer.pth", map_location="cuda", weights_only=True))

    resolved = {
        "scene": str(args.scene),
        "config": str(args.config),
        "model_path": str(args.model_path),
        "load_iteration": args.load_iteration,
        "arm": args.arm,
        "iterations": args.iterations,
        "seed": args.seed,
        "resume_from_iteration": first_iteration,
        "holdout_cameras": args.holdout_cameras,
        "training_camera_images": len(camera_indices),
        "channel_scales": channel_scales.detach().cpu().numpy().reshape(-1).tolist(),
        "population_size": gaussians.get_xyz.shape[0],
        "fps": fps,
        "frames": frames,
        "motion_branch": "combined",
        "residual_motion": "frozen_baseline",
        "gt_supervision": False,
        "track_supervision": False,
    }
    (args.out / "resolved_config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False) + "\n", encoding="utf-8")
    canonical_ply = args.model_path / "point_cloud" / f"iteration_{args.load_iteration}" / "point_cloud.ply"
    provenance = {
        "config_sha256": file_sha256(args.config),
        "offsets_sha256": file_sha256(args.scene / "offsets.json"),
        "canonical_ply_sha256": file_sha256(canonical_ply) if canonical_ply.is_file() else None,
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    background = torch.tensor([1.0, 1.0, 1.0], device="cuda")
    started = time.time()
    for iteration in range(first_iteration, args.iterations + 1):
        camera = cameras[random.choice(camera_indices)]
        custom_time = corrected_time(camera, fps, frames)
        package = render(
            camera,
            gaussians,
            pipeline,
            background,
            stage="fine",
            custom_time=torch.tensor(custom_time, device="cuda"),
            motion_components=components,
            motion_branch="combined",
            iteration=iteration,
        )
        target = camera.original_image.cuda()[:3]
        loss = loss_fn(package["render"], target)
        with torch.no_grad():
            raw_l1 = torch.abs(package["render"] - target).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError(f"Non-finite gradient at iteration {iteration}")
        optimizer.step()
        if iteration == 1 or iteration % 100 == 0 or iteration == args.iterations:
            with torch.no_grad():
                responsibilities, null = components.get_responsibilities(gaussians)
                record = {
                    "iteration": iteration,
                    "loss": float(loss.detach().cpu()),
                    "raw_l1": float(raw_l1.detach().cpu()),
                    "component_amplitude": trajectory.get_amplitude_m(),
                    "mean_responsibility": float(responsibilities.mean().detach().cpu()),
                    "component_support": int((responsibilities >= 0.5).sum().detach().cpu()),
                    "responsibility_entropy": float((-responsibilities * torch.log(responsibilities + 1e-12) - (1 - responsibilities) * torch.log(1 - responsibilities + 1e-12)).mean().detach().cpu()),
                    "mean_null": float(null.mean().detach().cpu()),
                    "elapsed_s": time.time() - started,
                    "reserved_gib": torch.cuda.memory_reserved() / 1024**3,
                }
            history.append(record)
            print(json.dumps(record), flush=True)
        if iteration % 500 == 0 or iteration == args.iterations:
            temporary = args.out / "training_checkpoint.tmp"
            rng_state = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(),
            }
            torch.save((gaussians.capture(), iteration, history, rng_state), temporary)
            temporary.replace(args.out / "training_checkpoint.pth")
            torch.save(optimizer.state_dict(), args.out / "optimizer.pth")
            torch.save(components.state_dict(), args.out / "motion_components.pth")
            torch.save(gaussians._motion_component_logits.detach(), args.out / "responsibilities.pth")
            torch.cuda.empty_cache()
        if iteration % 3000 == 0 or iteration == args.iterations:
            scene.save(iteration, "fine")

    export_motion(scene, gaussians, components, args.scene, args.out)
    with torch.no_grad():
        responsibilities, null = components.get_responsibilities(gaussians)
    summary = {
        "component_amplitude": trajectory.get_amplitude_m(),
        "axis": trajectory.u_axis.detach().cpu().numpy().tolist(),
        "a_trans": trajectory.a_trans.detach().cpu().numpy().tolist(),
        "b_trans": trajectory.b_trans.detach().cpu().numpy().tolist(),
        "frequency_hz": float(trajectory.effective_frequency_hz.cpu()),
        "responsibility_quantiles": np.quantile(responsibilities.detach().cpu().numpy(), [0, 0.1, 0.5, 0.9, 1]).tolist(),
        "mean_null": float(null.mean().detach().cpu()),
        "elapsed_s": time.time() - started,
    }
    result = {**resolved, "summary": summary, "history": history}
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mode": "filtered_loss", "arm": args.arm, "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
