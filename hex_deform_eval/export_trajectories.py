"""Export matched physical-time trajectories from an isolated checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import DATA_ROOT
from .evaluate import camera_times
from .known_motion_oracle import make_scene


def reference_times(scene_path: Path) -> dict[str, np.ndarray]:
    if (scene_path / "gt_motion_info.json").is_file():
        return camera_times(scene_path)
    offsets = json.loads((scene_path / "offsets.json").read_text(encoding="utf-8"))
    fps = float(offsets["fps"])
    frame_count = int(offsets["frame_count"])
    reference = offsets.get("reference_camera", "cam01")
    offset = float(offsets["offsets_s"].get(reference, 0.0))
    drift = float(offsets.get("drift_s_per_s", {}).get(reference, 0.0))
    exposure = float(offsets.get("exposure_s", 0.0))
    indices = np.arange(frame_count, dtype=np.float64)
    physical = (1.0 + drift) * indices / fps + offset + exposure / 2
    normalized = (physical * fps) / frame_count
    return {"reference_normalized": normalized, "reference_physical": physical}


def export(scene_path: Path, config: Path, model_path: Path, iteration: int, output: Path) -> None:
    from utils.render_utils import get_state_at_time

    scene, gaussians, _, _ = make_scene(config, scene_path, model_path, iteration)
    times = reference_times(scene_path)
    canonical = gaussians.get_xyz.detach().cpu().numpy()
    opacity = gaussians.get_opacity.detach().cpu().numpy().reshape(-1)

    def sample(normalized):
        states = []
        for value in normalized:
            camera = SimpleNamespace(time=float(value))
            states.append(get_state_at_time(gaussians, camera)[0].detach().cpu().numpy())
        return np.stack(states, axis=1)

    trajectory = sample(times["reference_normalized"])
    midpoint_normalized = (times["reference_normalized"][:-1] + times["reference_normalized"][1:]) / 2.0
    midpoint_physical = (times["reference_physical"][:-1] + times["reference_physical"][1:]) / 2.0
    offgrid = sample(midpoint_normalized)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        traj=trajectory,
        times=times["reference_normalized"],
        times_physical=times["reference_physical"],
        traj_offgrid=offgrid,
        times_offgrid=midpoint_normalized,
        times_offgrid_physical=midpoint_physical,
        canonical_xyz=canonical,
        opacity=opacity,
    )
    print({"output": str(output), "population": len(canonical), "times": trajectory.shape[1]})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=DATA_ROOT / "w11_s1_v4_short20")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=15000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.scene, args.config, args.model, args.iteration, args.out)


if __name__ == "__main__":
    main()
