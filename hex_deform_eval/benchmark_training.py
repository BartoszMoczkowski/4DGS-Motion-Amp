"""Benchmark short resumed training segments without running final evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import DATA_ROOT, RUNS_ROOT
from .known_motion_oracle import DEFAULT_CONFIG, make_scene, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["exposure", "exposure_nocheckpoint", "instant"], required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--clear-every", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = RUNS_ROOT / "known_motion_frozen_housing12k_seed0/train_out/training_checkpoint.pth"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    start_iteration = int(payload[1])
    del payload
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    scene, gaussians, optim, pipeline = make_scene(DEFAULT_CONFIG, DATA_ROOT / "w11_s1_v4_short20", args.out / "initial")
    torch.cuda.reset_peak_memory_stats()
    history = train(
        scene,
        gaussians,
        optim,
        pipeline,
        DATA_ROOT / "w11_s1_v4_short20",
        args.out,
        start_iteration + args.steps,
        0,
        checkpoint,
        0.005,
        args.mode != "instant",
        True,
        args.mode != "exposure_nocheckpoint",
        args.clear_every,
    )
    result = {
        "mode": args.mode,
        "start_iteration": start_iteration,
        "end_iteration": start_iteration + args.steps,
        "steps": args.steps,
        "clear_every": args.clear_every,
        "elapsed_s": history[-1]["elapsed_s"],
        "seconds_per_iteration": history[-1]["elapsed_s"] / args.steps,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
