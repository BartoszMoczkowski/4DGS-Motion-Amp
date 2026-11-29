"""Train controlled native HexPlane with optional direct GT displacement supervision."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from . import DATA_ROOT, PACKAGE_ROOT, RUNS_ROOT
from .evaluate import camera_times, compute_recovery, load_metadata
from .known_motion_oracle import camera_mask, image_metrics, make_scene
from .train_controlled import resolve_config

MID_EXPOSURE_S = 0.005
EXPOSURE_OFFSETS_S = (-0.004, -0.002, 0.0, 0.002, 0.004)


def displacement_loss(deformed, canonical, is_housing, physical_time, motion, scene_scale):
    axis = torch.as_tensor(motion["axis"], dtype=torch.float32, device=canonical.device)
    amplitude = float(motion["amplitude_3d_m"]) * scene_scale
    phase = 2 * np.pi * float(motion["frequency_hz"]) * physical_time
    displacement = amplitude * torch.sin(torch.tensor(phase, device=canonical.device)) * axis
    target = canonical.detach() + displacement[None, :] * is_housing[:, None].to(canonical.dtype)
    squared = ((deformed - target) ** 2).sum(dim=-1)
    housing_loss = squared[is_housing].mean()
    static_loss = squared[~is_housing].mean()
    normalized = (housing_loss + 0.1 * static_loss) / (amplitude * amplitude)
    return normalized, housing_loss / (amplitude * amplitude), static_loss / (amplitude * amplitude)


def project_differentiable(points: torch.Tensor, camera) -> torch.Tensor:
    hom = torch.cat([points, torch.ones((len(points), 1), device=points.device)], dim=1)
    projection = camera.full_proj_transform.to(device=points.device, dtype=points.dtype)
    clip = hom @ projection
    ndc = clip[:, :2] / clip[:, 3:4].clamp(min=1e-3)
    size = torch.tensor([camera.image_width, camera.image_height], device=points.device, dtype=points.dtype)
    return (ndc * 0.5 + 0.5) * size


def reprojection_loss(deformed, canonical, is_housing, physical_time, motion, scene_scale, camera):
    axis = torch.as_tensor(motion["axis"], dtype=torch.float32, device=canonical.device)
    amplitude = float(motion["amplitude_3d_m"]) * scene_scale
    phase = 2 * np.pi * float(motion["frequency_hz"]) * physical_time
    displacement = amplitude * torch.sin(torch.tensor(phase, device=canonical.device)) * axis
    target_xyz = canonical.detach() + displacement[None, :] * is_housing[:, None].to(canonical.dtype)
    predicted_uv = project_differentiable(deformed, camera)
    target_uv = project_differentiable(target_xyz, camera)
    hom = torch.cat([target_xyz, torch.ones((len(target_xyz), 1), device=target_xyz.device)], dim=1)
    projection = camera.full_proj_transform.to(device=target_xyz.device, dtype=target_xyz.dtype)
    target_clip = hom @ projection
    valid = (
        (target_clip[:, 3] > 1.0)
        & torch.isfinite(target_uv).all(dim=1)
        & (target_uv[:, 0] >= 0)
        & (target_uv[:, 0] < camera.image_width)
        & (target_uv[:, 1] >= 0)
        & (target_uv[:, 1] < camera.image_height)
    )
    squared = ((predicted_uv - target_uv) ** 2).sum(dim=-1)
    valid_housing = is_housing & valid
    valid_static = ~is_housing & valid
    housing_loss = squared[valid_housing].mean() if valid_housing.any() else squared.sum() * 0.0
    static_loss = squared[valid_static].mean() if valid_static.any() else squared.sum() * 0.0
    return housing_loss + 0.1 * static_loss, housing_loss, static_loss


def triangulated_displacement_loss(deformed, canonical, is_housing, target_displacement, amplitude):
    target = canonical.detach() + target_displacement
    squared = ((deformed - target) ** 2).sum(dim=-1)
    housing_loss = squared[is_housing].mean()
    static_loss = squared[~is_housing].mean()
    return (housing_loss + 0.1 * static_loss) / (amplitude * amplitude), housing_loss / (amplitude * amplitude), static_loss / (amplitude * amplitude)


def corrected_time(camera, fps: float, frames: int, offset_s: float = MID_EXPOSURE_S) -> float:
    return float(camera.time) + offset_s * fps / frames


def active_loss_weights(mode: str, trajectory_weight: float, reprojection_weight: float) -> tuple[float, float]:
    return (
        trajectory_weight if mode in {"C1", "C3", "C4"} else 0.0,
        reprojection_weight if mode in {"C2", "C4"} else 0.0,
    )


def export_and_evaluate(scene, gaussians, scene_path: Path, output: Path):
    from utils.render_utils import get_state_at_time

    motion, offsets, scale = load_metadata(scene_path)
    times = camera_times(scene_path)
    fps = float(offsets["fps"])
    frames = int(motion["frame_count"])
    normalized = times["reference_normalized"] + MID_EXPOSURE_S * fps / frames
    physical = times["reference_physical"] + MID_EXPOSURE_S
    states = []
    for value in normalized:
        states.append(get_state_at_time(gaussians, SimpleNamespace(time=float(value)))[0].cpu().numpy())
    trajectory = np.stack(states, axis=1)
    canonical = gaussians.get_xyz.detach().cpu().numpy()
    labels = np.load(scene_path / "gt_segmentation.npz")["labels"] == 1
    metrics = compute_recovery(trajectory, physical, {"housing": labels, "static": ~labels}, motion, scale)
    np.savez_compressed(
        output / "trajectories.npz",
        traj=trajectory,
        times=normalized,
        times_physical=physical,
        canonical_xyz=canonical,
        opacity=gaussians.get_opacity.detach().cpu().numpy().reshape(-1),
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


@torch.no_grad()
def evaluate_renders(scene, gaussians, pipeline, scene_path: Path, output: Path, limit: int):
    from gaussian_renderer import render

    motion, offsets, _ = load_metadata(scene_path)
    fps = float(offsets["fps"])
    frames = int(motion["frame_count"])
    background = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    records = []
    total = len(scene.getTrainCameras())
    if limit >= total:
        selected_indices = list(range(total))
    else:
        selected_indices = sorted(set(np.linspace(0, total - 1, limit, dtype=int).tolist()))
    for index in selected_indices:
        camera = scene.getTrainCameras()[index]
        images = []
        for offset in EXPOSURE_OFFSETS_S:
            custom_time = corrected_time(camera, fps, frames, MID_EXPOSURE_S + offset)
            images.append(render(
                camera,
                gaussians,
                pipeline,
                background,
                stage="fine",
                custom_time=torch.tensor(custom_time, device="cuda"),
            )["render"])
        image = torch.stack(images).mean(dim=0)
        target = camera.original_image.cuda()[:3]
        record = image_metrics(image, target, camera_mask(scene_path, camera))
        record.update({"camera": camera.cam_name, "frame": int(camera.frame_idx) + 1})
        records.append(record)
    summary = {
        "mean": {
            key: float(np.mean([record[key] for record in records]))
            for key in ("housing_l1", "background_l1", "full_l1", "full_psnr")
        },
        "records": records,
    }
    (output / "render_eval.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["C0", "C1", "C2", "C3", "C4"], required=True)
    parser.add_argument("--scene", type=Path, default=DATA_ROOT / "w11_s1_v4_short20")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=15000)
    parser.add_argument("--trajectory-weight", type=float, default=0.01)
    parser.add_argument("--reprojection-weight", type=float, default=0.05)
    parser.add_argument("--track-file", type=Path)
    parser.add_argument("--shared-init", type=Path)
    parser.add_argument("--shared-lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=6666)
    parser.add_argument("--render-eval-limit", type=int, default=200)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--load-iteration", type=int)
    parser.add_argument("--model-path", type=Path)
    args = parser.parse_args()
    if args.resume is not None and args.load_iteration is not None:
        raise ValueError("Use either --resume or --load-iteration, not both")
    if args.resume is None and args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    resolved = resolve_config(PACKAGE_ROOT / "configs/native_short20.yaml", args.out, args.iterations)
    resolved["ModelParams"]["source_path"] = str(args.scene)
    resolved_path = args.out / "resolved_config.yaml"
    resolved_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    load_model_path = args.model_path or args.out / "train_out"
    scene, gaussians, optim, pipeline = make_scene(resolved_path, args.scene, load_model_path, args.load_iteration)
    if args.load_iteration is not None:
        gaussians.spatial_lr_scale = scene.cameras_extent
    (args.out / "train_out").mkdir(parents=True, exist_ok=True)
    gaussians.training_setup(optim)
    motion, offsets, scene_scale = load_metadata(args.scene)
    fps = float(offsets["fps"])
    frames = int(motion["frame_count"])
    labels = np.load(args.scene / "gt_segmentation.npz")["labels"] == 1
    fourier_head = None
    fourier_optimizer = None
    if args.mode == "C4":
        if args.shared_init is None:
            raise ValueError("C4 requires --shared-init from a passing shared trajectory fit")
        from scene.fourier_rigid import FourierRigidHead

        shared = np.load(args.shared_init)
        fourier_head = FourierRigidHead(
            base_frequency_hz=float(shared["frequency_hz"]),
            learn_frequency=False,
            num_harmonics=1,
            fps=fps,
            image_length=frames,
            pure_rigid=True,
            static_background=False,
            init_dominant_axis=shared["axis"].tolist(),
            init_amplitude_m=float(shared["amplitude"]),
            init_pivot=shared["pivot"].tolist(),
        ).cuda()
        with torch.no_grad():
            fourier_head.amplitudes[0] = float(shared["amplitude"])
            fourier_head.phases[0] = float(shared["phase"])
        gaussians.fourier_head = fourier_head
        gaussians._roi_mask = torch.as_tensor(labels, device="cuda")
        fourier_optimizer = torch.optim.Adam(
            [fourier_head.axis_param, fourier_head.amplitudes, fourier_head.phases],
            lr=args.shared_lr,
        )

    from gaussian_renderer import render

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    background = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    housing_indices = torch.as_tensor(np.flatnonzero(labels), device="cuda")
    static_indices = torch.as_tensor(np.flatnonzero(~labels), device="cuda")
    track_displacement = None
    track_position_lookup = None
    if args.mode in {"C3", "C4"}:
        if args.track_file is None:
            raise ValueError(f"{args.mode} requires --track-file from a passing triangulation gate")
        tracks = np.load(args.track_file)
        complete = tracks["complete_tracks"]
        selected_indices = tracks["selected_indices"][complete]
        track_housing = tracks["is_housing"][complete]
        housing_indices = torch.as_tensor(selected_indices[track_housing], device="cuda")
        static_indices = torch.as_tensor(selected_indices[~track_housing], device="cuda")
        initial_xyz = tracks["initial_xyz"][complete]
        track_position_lookup = torch.full([len(labels)], -1, dtype=torch.long, device="cuda")
        track_position_lookup[torch.as_tensor(selected_indices, device="cuda")] = torch.arange(
            len(selected_indices), device="cuda"
        )
        track_displacement = torch.as_tensor(
            tracks["triangulated_xyz"][:, complete, :] - initial_xyz[None, :, :],
            dtype=torch.float32,
            device="cuda",
        )
        if len(housing_indices) < 16 or len(static_indices) < 16:
            raise ValueError("C3 requires at least 16 housing and 16 static tracks")
    history = []
    first_iteration = 1
    if args.load_iteration is not None:
        first_iteration = args.load_iteration + 1
    if args.resume is not None:
        model_params, completed_iteration, history = torch.load(args.resume, map_location="cuda", weights_only=False)
        gaussians.restore(model_params, optim)
        gaussians.spatial_lr_scale = scene.cameras_extent
        first_iteration = completed_iteration + 1
    started = time.time()

    for iteration in range(first_iteration, args.iterations + 1):
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
        camera = scene.getTrainCameras()[random.randrange(len(scene.getTrainCameras()))]
        custom_time = corrected_time(camera, fps, frames)
        physical_time = float(camera.physical_time) + MID_EXPOSURE_S
        package = render(
            camera,
            gaussians,
            pipeline,
            background,
            stage="fine",
            custom_time=torch.tensor(custom_time, device="cuda"),
            fourier_head=fourier_head,
        )
        target = camera.original_image.cuda()[:3]
        l1 = torch.abs(package["render"] - target).mean()
        trajectory_loss = torch.zeros((), device="cuda")
        housing_loss = torch.zeros((), device="cuda")
        static_loss = torch.zeros((), device="cuda")
        reprojection = torch.zeros((), device="cuda")
        if args.mode in {"C1", "C2", "C3", "C4"}:
            selected = torch.cat([
                housing_indices[torch.randint(0, len(housing_indices), (1024,), device="cuda")],
                static_indices[torch.randint(0, len(static_indices), (256,), device="cuda")],
            ])
            is_housing = torch.cat([
                torch.ones(1024, dtype=torch.bool, device="cuda"),
                torch.zeros(256, dtype=torch.bool, device="cuda"),
            ])
            time_tensor = torch.full((len(selected), 1), custom_time, device="cuda")
            deformed = gaussians._deformation(
                gaussians.get_xyz[selected],
                gaussians._scaling[selected],
                gaussians._rotation[selected],
                gaussians._opacity[selected],
                gaussians.get_features[selected],
                time_tensor,
            )[0]
            if args.mode == "C1":
                trajectory_loss, housing_loss, static_loss = displacement_loss(
                    deformed,
                    gaussians.get_xyz[selected],
                    is_housing,
                    physical_time,
                    motion,
                    scene_scale,
                )
            elif args.mode == "C2":
                reprojection, housing_loss, static_loss = reprojection_loss(
                    deformed,
                    gaussians.get_xyz[selected],
                    is_housing,
                    physical_time,
                    motion,
                    scene_scale,
                    camera,
                )
            elif args.mode == "C3":
                displacement = track_displacement[int(camera.frame_idx), track_position_lookup[selected]]
                amplitude = float(motion["amplitude_3d_m"]) * scene_scale
                trajectory_loss, housing_loss, static_loss = triangulated_displacement_loss(
                    deformed,
                    gaussians.get_xyz[selected],
                    is_housing,
                    displacement,
                    amplitude,
                )
            else:
                translation, _, _ = fourier_head.compute_translation_and_rotation(time_tensor)
                deformed = torch.where(
                    is_housing[:, None],
                    gaussians.get_xyz[selected] + translation,
                    deformed,
                )
                displacement = track_displacement[int(camera.frame_idx), track_position_lookup[selected]]
                amplitude = float(motion["amplitude_3d_m"]) * scene_scale
                trajectory_loss, housing_loss, static_loss = triangulated_displacement_loss(
                    deformed,
                    gaussians.get_xyz[selected],
                    is_housing,
                    displacement,
                    amplitude,
                )
                reprojection, housing_loss, static_loss = reprojection_loss(
                    deformed,
                    gaussians.get_xyz[selected],
                    is_housing,
                    physical_time,
                    motion,
                    scene_scale,
                    camera,
                )
        loss = l1 + args.trajectory_weight * trajectory_loss + args.reprojection_weight * reprojection
        gaussians.optimizer.zero_grad(set_to_none=True)
        if fourier_optimizer is not None:
            fourier_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gaussians.optimizer.step()
        if fourier_optimizer is not None:
            fourier_optimizer.step()

        if iteration == 1 or iteration % 100 == 0 or iteration == args.iterations:
            record = {
                "iteration": iteration,
                "l1": float(l1.detach().cpu()),
                "trajectory_loss": float(trajectory_loss.detach().cpu()),
                "reprojection_loss": float(reprojection.detach().cpu()),
                "housing_trajectory_loss": float(housing_loss.detach().cpu()),
                "static_trajectory_loss": float(static_loss.detach().cpu()),
                "loss": float(loss.detach().cpu()),
                "elapsed_s": time.time() - started,
                "reserved_gib": torch.cuda.memory_reserved() / 1024**3,
            }
            history.append(record)
            print(json.dumps(record), flush=True)
        if iteration % 500 == 0 or iteration == args.iterations:
            checkpoint = args.out / "train_out/training_checkpoint.pth"
            temporary = args.out / "train_out/training_checkpoint.tmp"
            torch.save((gaussians.capture(), iteration, history), temporary)
            temporary.replace(checkpoint)
            if fourier_head is not None:
                torch.save(fourier_head.state_dict(), args.out / "train_out/fourier_head.pth")
                (args.out / "train_out/fourier_head_state.json").write_text(
                    json.dumps(fourier_head.get_summary(), indent=2) + "\n", encoding="utf-8"
                )
            torch.cuda.empty_cache()
        if iteration % 3000 == 0 or iteration == args.iterations:
            scene.save(iteration, "fine")

    metrics = export_and_evaluate(scene, gaussians, args.scene, args.out)
    render_eval = evaluate_renders(scene, gaussians, pipeline, args.scene, args.out, args.render_eval_limit)
    trajectory_weight, reprojection_weight = active_loss_weights(
        args.mode, args.trajectory_weight, args.reprojection_weight
    )
    result = {
        "mode": args.mode,
        "scene": str(args.scene),
        "iterations": args.iterations,
        "trajectory_weight": trajectory_weight,
        "reprojection_weight": reprojection_weight,
        "track_file": str(args.track_file) if args.track_file else None,
        "shared_init": str(args.shared_init) if args.shared_init else None,
        "shared_summary": fourier_head.get_summary() if fourier_head is not None else None,
        "seed": args.seed,
        "resumed_from": str(args.resume) if args.resume else None,
        "load_iteration": args.load_iteration,
        "model_path": str(load_model_path),
        "metrics": metrics,
        "render_eval": render_eval,
        "history": history,
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mode": args.mode, "metrics": metrics, "render_eval": render_eval["mean"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
