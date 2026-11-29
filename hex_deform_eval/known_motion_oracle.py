"""Evaluate or train Gaussian splatting with exact W11 housing motion imposed."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import DATA_ROOT, REPO_ROOT, RUNS_ROOT
from .evaluate import load_metadata

DEFAULT_CONFIG = REPO_ROOT / "runs/w11_s1_v4-30050ee9/train_default_arguments_bridge.py"
DEFAULT_CHECKPOINT = REPO_ROOT / "runs/w11_s1_v4-30050ee9/train_out"


def load_groups(config_path: Path):
    import mmengine
    from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams
    from utils.params_utils import merge_hparams

    model_parser = ArgumentParser()
    optim_parser = ArgumentParser()
    pipeline_parser = ArgumentParser()
    hidden_parser = ArgumentParser()
    model = ModelParams(model_parser)
    optim = OptimizationParams(optim_parser)
    pipeline = PipelineParams(pipeline_parser)
    hidden = ModelHiddenParams(hidden_parser)
    defaults = {}
    for parser in (model_parser, optim_parser, pipeline_parser, hidden_parser):
        defaults.update(vars(parser.parse_args([])))
    args = argparse.Namespace(**defaults)
    args = merge_hparams(args, mmengine.Config.fromfile(str(config_path)))
    return model.extract(args), optim.extract(args), pipeline.extract(args), hidden.extract(args)


def make_scene(config: Path, source: Path, model_path: Path, load_iteration: int | None = None):
    from scene import GaussianModel, Scene

    dataset, optim, pipeline, hidden = load_groups(config)
    dataset.source_path = str(source)
    dataset.model_path = str(model_path)
    gaussians = GaussianModel(dataset.sh_degree, hidden)
    scene = Scene(dataset, gaussians, load_iteration=load_iteration)
    return scene, gaussians, optim, pipeline


def housing_membership(gaussians, scene_path: Path) -> torch.Tensor:
    labels = np.load(scene_path / "gt_segmentation.npz")["labels"]
    if len(labels) == gaussians.get_xyz.shape[0]:
        return torch.as_tensor(labels == 1, device="cuda")
    motion, _, scale = load_metadata(scene_path)
    center = np.asarray(motion["housing_center"]) * scale
    bounds = np.asarray(motion["housing_bbox"]) * scale
    half = (bounds[1] - bounds[0]) / 2.0
    xyz = gaussians.get_xyz.detach().cpu().numpy()
    mask = np.all(np.abs(xyz - center) <= half * 1.05, axis=1)
    return torch.as_tensor(mask, device="cuda")


def render_known(
    viewpoint_camera,
    gaussians,
    pipeline,
    background,
    housing: torch.Tensor,
    physical_time: float,
    motion: dict,
    scene_scale: float,
    amplitude_scale: float,
    opacity_override=None,
):
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    means3D = gaussians.get_xyz
    means2D = torch.zeros_like(means3D, device="cuda", requires_grad=True)
    axis = torch.as_tensor(motion["axis"], dtype=torch.float32, device="cuda")
    phase = math.radians(float(motion.get("phase_deg", 0.0)))
    displacement = (
        float(motion["amplitude_3d_m"])
        * scene_scale
        * amplitude_scale
        * math.sin(2 * math.pi * float(motion["frequency_hz"]) * physical_time + phase)
    ) * axis
    positions = means3D + displacement[None, :] * housing[:, None].to(means3D.dtype)

    settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=math.tan(viewpoint_camera.FoVx * 0.5),
        tanfovy=math.tan(viewpoint_camera.FoVy * 0.5),
        bg=background,
        scale_modifier=1.0,
        viewmatrix=viewpoint_camera.world_view_transform.cuda(),
        projmatrix=viewpoint_camera.full_proj_transform.cuda(),
        sh_degree=gaussians.active_sh_degree,
        campos=viewpoint_camera.camera_center.cuda(),
        prefiltered=False,
        debug=False,
    )
    rasterizer = GaussianRasterizer(settings)
    image, radii, depth = rasterizer(
        means3D=positions,
        means2D=means2D,
        shs=gaussians.get_features,
        colors_precomp=None,
        opacities=gaussians.opacity_activation(
            gaussians._opacity if opacity_override is None else opacity_override
        ),
        scales=gaussians.scaling_activation(gaussians._scaling),
        rotations=gaussians.rotation_activation(gaussians._rotation),
        cov3D_precomp=None,
    )
    return image


def render_observation(
    viewpoint_camera,
    gaussians,
    pipeline,
    background,
    housing,
    physical_time,
    motion,
    scene_scale,
    amplitude_scale,
    exposure_integral=False,
    opacity_override=None,
    checkpoint_exposure=True,
):
    offsets = (-0.004, -0.002, 0.0, 0.002, 0.004) if exposure_integral else (0.0,)
    images = None
    for offset in offsets:
        def render_sample(dummy, sample_offset=offset):
            return render_known(
                viewpoint_camera,
                gaussians,
                pipeline,
                background,
                housing,
                physical_time + sample_offset,
                motion,
                scene_scale,
                amplitude_scale,
                opacity_override,
            )

        if len(offsets) > 1 and torch.is_grad_enabled() and checkpoint_exposure:
            from torch.utils.checkpoint import checkpoint

            image = checkpoint(render_sample, torch.zeros(1, device="cuda"), use_reentrant=False)
        else:
            image = render_sample(None)
        contribution = image / len(offsets)
        images = contribution if images is None else images + contribution
    return images


def camera_mask(scene_path: Path, camera) -> torch.Tensor:
    path = (
        scene_path
        / "motion_masks"
        / camera.cam_name
        / f"frame_{camera.frame_idx + 1:05d}.png"
    )
    mask = np.asarray(Image.open(path).convert("L")) > 127
    return torch.as_tensor(mask, device="cuda")


def image_metrics(render, target, mask):
    difference = torch.abs(render - target)
    expanded = mask.unsqueeze(0)
    housing_l1 = difference[expanded.expand_as(difference)].mean()
    background_l1 = difference[(~expanded).expand_as(difference)].mean()
    mse = torch.mean((render - target) ** 2)
    return {
        "housing_l1": float(housing_l1.detach().cpu()),
        "background_l1": float(background_l1.detach().cpu()),
        "full_l1": float(difference.mean().detach().cpu()),
        "full_psnr": float((-10.0 * torch.log10(mse + 1e-12)).detach().cpu()),
    }


@torch.no_grad()
def evaluate_all(scene, gaussians, pipeline, scene_path: Path, amplitudes=(0.0, 0.5, 1.0), previews: Path | None = None, time_offset_s: float = 0.0, exposure_integral: bool = False):
    motion, _, scale = load_metadata(scene_path)
    background = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    housing = housing_membership(gaussians, scene_path)
    results = {}
    for amplitude in amplitudes:
        records = []
        for index in range(len(scene.getTrainCameras())):
            camera = scene.getTrainCameras()[index]
            physical_time = float(camera.physical_time)
            target = camera.original_image.cuda()[:3]
            mask = camera_mask(scene_path, camera)
            render = render_observation(
                camera, gaussians, pipeline, background, housing, physical_time + time_offset_s, motion, scale, amplitude, exposure_integral
            )
            record = image_metrics(render, target, mask)
            record.update({"camera": camera.cam_name, "frame": int(camera.frame_idx) + 1})
            records.append(record)
            if previews is not None and camera.frame_idx in {0, 9, 19}:
                destination = previews / f"amp_{amplitude:g}" / camera.cam_name
                destination.mkdir(parents=True, exist_ok=True)
                array = (render.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                Image.fromarray(array).save(destination / f"frame_{camera.frame_idx + 1:05d}.png")
        results[f"amp_{amplitude:g}"] = {
            "mean": {
                key: float(np.mean([record[key] for record in records]))
                for key in ("housing_l1", "background_l1", "full_l1", "full_psnr")
            },
            "records": records,
        }
    return results


def initial_scaling(scene_path: Path) -> torch.Tensor:
    from simple_knn._C import distCUDA2

    segmentation = np.load(scene_path / "gt_segmentation.npz")
    points = torch.from_numpy(segmentation["points"].astype(np.float32)).cuda()
    dist2 = torch.clamp_min(distCUDA2(points), 0.0000001)
    return torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)


def freeze_housing_gradients(gaussians, housing: torch.Tensor):
    allowed = (~housing).to(dtype=torch.float32)[:, None]
    for name in ("_xyz", "_scaling", "_rotation"):
        tensor = getattr(gaussians, name)
        tensor.register_hook(lambda gradient, mask=allowed: gradient * mask)


def save_checkpoint(scene, output: Path, iteration: int):
    scene.save(iteration, "fine")


def train(scene, gaussians, optim, pipeline, scene_path: Path, output: Path, iterations: int, seed: int, resume: Path | None = None, time_offset_s: float = 0.0, exposure_integral: bool = False, freeze_housing_geometry: bool = False, checkpoint_exposure: bool = True, cache_clear_interval: int = 0, anchor_position_weight: float = 0.0, anchor_scale_weight: float = 0.0):
    random.seed(seed)
    torch.manual_seed(seed)
    motion, _, scale = load_metadata(scene_path)
    background = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    housing = housing_membership(gaussians, scene_path)
    first_iteration = 1
    history = []
    if resume is not None:
        model_params, first_iteration, saved_history, rng_state = torch.load(resume, map_location="cuda", weights_only=False)
        gaussians.restore(model_params, optim)
        gaussians.spatial_lr_scale = scene.cameras_extent
        history = saved_history
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"].cpu())
        first_iteration += 1
    else:
        gaussians.training_setup(optim)
    if freeze_housing_geometry:
        freeze_housing_gradients(gaussians, housing)
    anchor_xyz = None
    anchor_scaling = None
    if anchor_position_weight > 0 or anchor_scale_weight > 0:
        segmentation = np.load(scene_path / "gt_segmentation.npz")
        anchor_xyz = torch.as_tensor(segmentation["points"], dtype=torch.float32, device="cuda")
        anchor_scaling = initial_scaling(scene_path)
    started = time.time()
    for iteration in range(first_iteration, iterations + 1):
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
        index = random.randrange(len(scene.getTrainCameras()))
        camera = scene.getTrainCameras()[index]
        target = camera.original_image.cuda()[:3]
        render = render_observation(
            camera,
            gaussians,
            pipeline,
            background,
            housing,
            float(camera.physical_time) + time_offset_s,
            motion,
            scale,
            1.0,
            exposure_integral,
            checkpoint_exposure=checkpoint_exposure,
        )
        loss = torch.abs(render - target).mean()
        position_anchor = torch.zeros((), device="cuda")
        scale_anchor = torch.zeros((), device="cuda")
        if anchor_position_weight > 0:
            position_anchor = ((gaussians._xyz[housing] - anchor_xyz[housing]) ** 2).mean()
            loss = loss + anchor_position_weight * position_anchor
        if anchor_scale_weight > 0:
            scale_anchor = ((gaussians._scaling[housing] - anchor_scaling[housing]) ** 2).mean()
            loss = loss + anchor_scale_weight * scale_anchor
        gaussians.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gaussians.optimizer.step()
        if cache_clear_interval > 0 and iteration % cache_clear_interval == 0:
            torch.cuda.empty_cache()
        if iteration == 1 or iteration % 100 == 0 or iteration == iterations:
            record = {
                "iteration": iteration,
                "l1": float(torch.abs(render - target).mean().detach().cpu()),
                "loss": float(loss.detach().cpu()),
                "position_anchor": float(position_anchor.detach().cpu()),
                "scale_anchor": float(scale_anchor.detach().cpu()),
                "elapsed_s": time.time() - started,
            }
            history.append(record)
            print(json.dumps(record), flush=True)
        if iteration % 500 == 0 or iteration == iterations:
            checkpoint = output / "training_checkpoint.pth"
            temporary = output / "training_checkpoint.tmp"
            rng_state = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            }
            torch.save((gaussians.capture(), iteration, history, rng_state), temporary)
            temporary.replace(checkpoint)
            torch.cuda.empty_cache()
        if iteration % 3000 == 0 or iteration == iterations:
            save_checkpoint(scene, output, iteration)
    return history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["evaluate", "train"], required=True)
    parser.add_argument("--scene", type=Path, default=DATA_ROOT / "w11_s1_v4_short20")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--load-iteration", type=int, default=15000)
    parser.add_argument("--iterations", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--time-offset-s", type=float, default=0.0)
    parser.add_argument("--exposure-integral", action="store_true")
    parser.add_argument("--freeze-housing-geometry", action="store_true")
    parser.add_argument("--instantaneous-training", action="store_true")
    parser.add_argument("--no-exposure-checkpoint", action="store_true")
    parser.add_argument("--anchor-position-weight", type=float, default=0.0)
    parser.add_argument("--anchor-scale-weight", type=float, default=0.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.resume is None and args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    load_iteration = args.load_iteration if args.mode == "evaluate" else None
    model_path = args.checkpoint if args.mode == "evaluate" else args.out / "train_out"
    scene, gaussians, optim, pipeline = make_scene(args.config, args.scene, model_path, load_iteration)
    history = None
    if args.mode == "train":
        model_path.mkdir(parents=True, exist_ok=True)
        history = train(scene, gaussians, optim, pipeline, args.scene, model_path, args.iterations, args.seed, args.resume, args.time_offset_s, args.exposure_integral and not args.instantaneous_training, args.freeze_housing_geometry, not args.no_exposure_checkpoint, 0, args.anchor_position_weight, args.anchor_scale_weight)
    results = evaluate_all(scene, gaussians, pipeline, args.scene, previews=args.out / "previews", time_offset_s=args.time_offset_s, exposure_integral=args.exposure_integral)
    summary = {
        "mode": args.mode,
        "seed": args.seed,
        "iterations": args.iterations if args.mode == "train" else 0,
        "load_iteration": load_iteration,
        "time_offset_s": args.time_offset_s,
        "exposure_integral": args.exposure_integral,
        "training_exposure_integral": args.exposure_integral and not args.instantaneous_training,
        "checkpoint_exposure": not args.no_exposure_checkpoint,
        "freeze_housing_geometry": args.freeze_housing_geometry,
        "anchor_position_weight": args.anchor_position_weight,
        "anchor_scale_weight": args.anchor_scale_weight,
        "population": int(gaussians.get_xyz.shape[0]),
        "housing_population": int(housing_membership(gaussians, args.scene).sum().cpu()),
        "results": results,
        "history": history,
    }
    zero = results["amp_0"]["mean"]
    full = results["amp_1"]["mean"]
    summary["housing_error_reduction"] = float(zero["housing_l1"] - full["housing_l1"])
    summary["housing_error_ratio"] = float(full["housing_l1"] / zero["housing_l1"])
    (args.out / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary | {"results": "omitted", "history": "omitted"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
