"""Controlled 6-arm background-reuse ablation driver on 8_12_turbine_vibration_undistorted.

Runs:
  1. 8_12_ablation_armA_6k          - From scratch (no BG), 500 coarse + 6000 fine
  2. 8_12_ablation_armB_6k          - Warm start (trainable BG), 500 coarse + 6000 fine
  3. 8_12_ablation_armD1_6k_percam  - Compositional frozen BG + per_camera_affine, 500 + 6000
  4. 8_12_ablation_armD2_3k_percam  - Compositional frozen BG + per_camera_affine, 250 + 3000
  5. 8_12_ablation_armD3_3k_noapp   - Compositional frozen BG + appearance=none, 250 + 3000
  6. 8_12_ablation_armC_3k_fgeom    - Frozen geometry + trainable BG SH, 250 + 3000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "orchestrator"))

from pipeline import api
from pipeline.artifacts import Artifact

SCENE_PATH = (REPO_ROOT / "data" / "multipleview" / "8_12_turbine_vibration_undistorted").resolve()
ROI_BBOX = [-1.597, 1.65, 0.939, 1.478, 4.186, 3.192]

ARMS = [
    (
        "8_12_ablation_armA_6k",
        "bg_reuse_base",
        {
            "model": {"background_mode": "none", "background_asset": ""},
            "optim": {
                "dataloader": True,
                "coarse_iterations": 500,
                "iterations": 6000,
                "densify_until_iter": 4000,
                "max_points": 150000,
            },
            "train": {
                "test_iterations": [1000, 2000, 3000, 4500, 6000],
                "save_iterations": [3000, 6000],
            },
        },
    ),
    (
        "8_12_ablation_armB_6k",
        "bg_reuse_8_12",
        {
            "model": {"background_mode": "warm_start", "background_asset": "8_12_background"},
            "optim": {
                "dataloader": True,
                "coarse_iterations": 500,
                "iterations": 6000,
                "densify_until_iter": 4000,
                "max_points": 360000,
            },
            "train": {
                "test_iterations": [1000, 2000, 3000, 4500, 6000],
                "save_iterations": [3000, 6000],
            },
        },
    ),
    (
        "8_12_ablation_armD1_6k_percam",
        "bg_reuse_8_12",
        {
            "model": {"background_mode": "compositional", "background_asset": "8_12_background"},
            "optim": {
                "dataloader": True,
                "coarse_iterations": 500,
                "iterations": 6000,
                "densify_until_iter": 4000,
                "fg_max_points": 80000,
                "fg_roi_pad_m": 0.25,
                "appearance_mode": "per_camera_affine",
                "appearance_warmup_iters": 100,
                "bg_alignment_min_psnr": 14.0,
            },
            "train": {
                "test_iterations": [1000, 2000, 3000, 4500, 6000],
                "save_iterations": [3000, 6000],
            },
        },
    ),
    (
        "8_12_ablation_armD2_3k_percam",
        "bg_reuse_8_12",
        {
            "model": {"background_mode": "compositional", "background_asset": "8_12_background"},
            "optim": {
                "dataloader": True,
                "coarse_iterations": 250,
                "iterations": 3000,
                "densify_until_iter": 2200,
                "fg_max_points": 80000,
                "fg_roi_pad_m": 0.25,
                "appearance_mode": "per_camera_affine",
                "appearance_warmup_iters": 100,
                "bg_alignment_min_psnr": 14.0,
            },
            "train": {
                "test_iterations": [1000, 2000, 3000],
                "save_iterations": [3000],
            },
        },
    ),
    (
        "8_12_ablation_armD3_3k_noapp",
        "bg_reuse_8_12",
        {
            "model": {"background_mode": "compositional", "background_asset": "8_12_background"},
            "optim": {
                "dataloader": True,
                "coarse_iterations": 250,
                "iterations": 3000,
                "densify_until_iter": 2200,
                "fg_max_points": 80000,
                "fg_roi_pad_m": 0.25,
                "appearance_mode": "none",
                "appearance_warmup_iters": 0,
                "bg_alignment_min_psnr": 14.0,
            },
            "train": {
                "test_iterations": [1000, 2000, 3000],
                "save_iterations": [3000],
            },
        },
    ),
    (
        "8_12_ablation_armC_3k_fgeom",
        "bg_reuse_8_12",
        {
            "model": {"background_mode": "frozen_geom", "background_asset": "8_12_background"},
            "optim": {
                "dataloader": True,
                "coarse_iterations": 250,
                "iterations": 3000,
                "densify_until_iter": 2200,
                "fg_max_points": 80000,
                "fg_roi_pad_m": 0.25,
                "appearance_mode": "none",
                "appearance_warmup_iters": 0,
                "bg_alignment_min_psnr": 14.0,
            },
            "train": {
                "test_iterations": [1000, 2000, 3000],
                "save_iterations": [3000],
            },
        },
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="Run only matching run_ids")
    args = parser.parse_args()

    selected = ARMS if not args.only else [a for a in ARMS if a[0] in args.only]
    timings = {}
    for run_id, preset, overrides in selected:
        manifest_file = REPO_ROOT / "runs" / run_id / "manifest.json"
        if manifest_file.is_file():
            m = json.loads(manifest_file.read_text(encoding="utf-8"))
            if m.get("stages", {}).get("train.default", {}).get("status") in ("success", "completed"):
                print(f"[suite] Skipping already-completed {run_id}", flush=True)
                continue

        print(f"\n[suite] === Starting {run_id} (preset={preset}) ===", flush=True)
        t0 = time.monotonic()
        api.run_pipeline(
            preset,
            run_id=run_id,
            only=["train.default"],
            overrides=overrides,
            external_artifacts={
                "scene": Artifact(
                    name="scene",
                    kind="dataset",
                    path=str(SCENE_PATH),
                    producing_stage="external",
                )
            },
            force=True,
        )
        dt = round(time.monotonic() - t0, 1)
        timings[run_id] = dt
        print(f"[suite] === Finished {run_id} in {dt}s ===", flush=True)

    print("\n[suite] ALL SELECTED ARMS COMPLETE:", json.dumps(timings, indent=2), flush=True)


if __name__ == "__main__":
    main()
