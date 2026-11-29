"""Render learned short-clip checkpoints and build all-camera comparison sheets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from . import DATA_ROOT, RUNS_ROOT
from .known_motion_oracle import make_scene


def render_arm(scene_path: Path, config: Path, model: Path, output: Path) -> None:
    from gaussian_renderer import render

    scene, gaussians, _, pipeline = make_scene(config, scene_path, model, 15000)
    background = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    for index in range(len(scene.getTrainCameras())):
        camera = scene.getTrainCameras()[index]
        if camera.frame_idx not in {0, 9, 19}:
            continue
        with torch.no_grad():
            image = render(camera, gaussians, pipeline, background, stage="fine")["render"]
        destination = output / camera.cam_name
        destination.mkdir(parents=True, exist_ok=True)
        array = (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(array).save(destination / f"frame_{camera.frame_idx + 1:05d}.png")


def comparison_sheets(scene: Path, runs: Path, output: Path) -> None:
    sources = [
        ("Input", scene),
        ("Known zero", runs / "known_motion_train15k_seed0/previews/amp_0"),
        ("Known GT", runs / "known_motion_train15k_seed0/previews/amp_1"),
        ("E0 stock", runs / "E0_stock_short20/previews"),
        ("E1 controlled", runs / "E1_native_short20/previews"),
    ]
    for camera_index in range(1, 11):
        camera = f"cam{camera_index:02d}"
        for frame in (1, 10, 20):
            tiles = []
            for label, root in sources:
                candidates = [
                    root / camera / f"frame_{frame:05d}.png",
                    root / camera / f"frame_{frame:05d}.jpg",
                ]
                path = next((candidate for candidate in candidates if candidate.is_file()), None)
                if path is None:
                    raise FileNotFoundError(f"Missing {label} image for {camera} frame {frame}")
                image = Image.open(path).convert("RGB").resize((640, 360))
                tile = Image.new("RGB", (640, 390), "white")
                tile.paste(image, (0, 30))
                ImageDraw.Draw(tile).text((10, 8), label, fill="black")
                tiles.append(tile)
            sheet = Image.new("RGB", (640 * len(tiles), 390), "white")
            for index, tile in enumerate(tiles):
                sheet.paste(tile, (index * 640, 0))
            destination = output / camera
            destination.mkdir(parents=True, exist_ok=True)
            sheet.save(destination / f"frame_{frame:05d}_comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=DATA_ROOT / "w11_s1_v4_short20")
    parser.add_argument("--runs", type=Path, default=RUNS_ROOT)
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()
    if not args.skip_render:
        for arm, config in (("E0_stock_short20", "stock_short20.yaml"), ("E1_native_short20", "native_short20.yaml")):
            output = args.runs / arm
            render_arm(args.scene, output / "resolved_config.yaml", output / "train_out", output / "previews")
    comparison_sheets(args.scene, args.runs, args.runs / "comparisons")


if __name__ == "__main__":
    main()
