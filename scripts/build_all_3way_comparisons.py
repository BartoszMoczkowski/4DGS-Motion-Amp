"""
build_all_3way_comparisons.py — Render, compress, and collect 3-way comparisons for all completed w_e runs.
Panels: [Original Capture (cam01) | 4DGS RGB Reconstruction | Motion Clusters]
Output destination: runs/comparison_3way_collection/
Target file size: < 10 MB per video.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_3way_comparison import assemble_comparison

RUNS = [
    {
        "id": "turbine_r1_missing_6_w1_e1a-5c67daa2",
        "label": "01_w1_e1a_fixed_offsets_3way.mp4",
        "description": "W1 (E1a): Fixed RTP/RTCP Sidecar Hardware Offsets Baseline",
    },
    {
        "id": "turbine_r1_missing_6_w1_e1b-5a361a54",
        "label": "02_w1_e1b_learnable_offsets_3way.mp4",
        "description": "W1 (E1b): Guarded Learnable Per-Camera Offsets (Anchor Cam01, Sigma=5ms)",
    },
    {
        "id": "turbine_r1_missing_6_w3_e2-fda6282c",
        "label": "03_w3_e2_soft_loss_weights_3way.mp4",
        "description": "W3 (E2): Continuous Sum-Normalized Soft Loss Weighting",
    },
    {
        "id": "turbine_r1_missing_6_w3_e2_residual_l2-10e6ad8b",
        "label": "04_w3_e2_residual_l2_control_3way.mp4",
        "description": "W3/W4 Control: E2 + Residual L2 Penalty (Component Frozen at 0)",
    },
    {
        "id": "turbine_r1_missing_6_w4_e3-625cdb58",
        "label": "05_w4_e3_active_components_3way.mp4",
        "description": "W4 (E3 Active): Fourier Motion Components (K=1) + Residual HexPlane",
    },
]

OUT_COLLECTION_DIR = REPO_ROOT / "runs" / "comparison_3way_collection"


def main():
    OUT_COLLECTION_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    print(f"================================================================================")
    print(f"COLLECTING & COMPRESSING 3-WAY COMPARISONS FOR {len(RUNS)} RUNS")
    print(f"Output Collection Directory: {OUT_COLLECTION_DIR}")
    print(f"================================================================================\n")

    summary_records = []

    for idx, item in enumerate(RUNS, start=1):
        run_id = item["id"]
        out_name = item["label"]
        desc = item["description"]

        print(f"[{idx}/{len(RUNS)}] Processing {run_id} ({desc})...")
        run_dir = REPO_ROOT / "runs" / run_id
        renders_dir = run_dir / "segmentation_renders"
        raw_comp_path = renders_dir / "comparison_3way_cam01.mp4"

        # 1. Assemble raw 3-way video if not present
        if not raw_comp_path.is_file():
            print(f"  Generating raw 3-way comparison video for {run_id}...")
            assemble_comparison(run_id, camera="cam01", fps=25)
        else:
            print(f"  Raw 3-way comparison already exists at {raw_comp_path.name} ({raw_comp_path.stat().st_size / (1024*1024):.2f} MB)")

        if not raw_comp_path.is_file():
            raise FileNotFoundError(f"Failed to generate {raw_comp_path}")

        # 2. Compress to target < 10 MB using libx264 with CRF 25
        target_path = OUT_COLLECTION_DIR / out_name
        print(f"  Compressing to {target_path.name} (CRF 25, yuv420p)...")
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i", str(raw_comp_path),
            "-c:v", "libx264",
            "-crf", "25",
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            str(target_path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg compression failed: {res.stderr.decode('utf-8', errors='ignore')}")

        final_size_mb = target_path.stat().st_size / (1024 * 1024)
        print(f"  -> Successfully generated: {target_path.name} [{final_size_mb:.2f} MB]\n")
        assert final_size_mb < 10.0, f"File {target_path} exceeded 10 MB limit ({final_size_mb:.2f} MB)"

        summary_records.append({
            "run_id": run_id,
            "filename": out_name,
            "size_mb": final_size_mb,
            "path": target_path,
            "description": desc,
        })

    # Summary table
    print("\n" + "=" * 95)
    print("ALL 3-WAY COMPARISONS COMPLETED & COLLECTED (<10 MB)")
    print("=" * 95)
    print(f"{'Filename':<38} | {'Size':<8} | {'Run ID':<40}")
    print("-" * 95)
    for rec in summary_records:
        print(f"{rec['filename']:<38} | {rec['size_mb']:>5.2f} MB | {rec['run_id']:<40}")
    print("=" * 95)
    print(f"Files saved in: {OUT_COLLECTION_DIR}\n")


if __name__ == "__main__":
    main()
