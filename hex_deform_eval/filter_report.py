"""Summarize controlled filtered-loss experiment results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    lines = [
        "# End-to-end filtered-loss results",
        "",
        "No GT or sparse-track supervision is used during training. Synthetic GT is used only in post-training evaluation.",
        "",
    ]
    for scene in ("original", "h265", "real"):
        runs = [run for run in results["runs"] if run["scene"] == scene]
        if not runs:
            continue
        lines.extend([f"## {scene}", ""])
        if scene == "real":
            lines.extend([
                "| Arm | Seed | Housing support | Model amplitude | Static leakage | Held-out/raw improvement | PSNR |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ])
            for run in runs:
                motion = run["evaluation"]["motion"]
                render = run["evaluation"].get("render_eval_heldout_mean", run["evaluation"]["render_eval_mean"])
                lines.append(
                    f"| {run['arm']} | {run['seed']} | {motion['housing_count']} | "
                    f"{motion.get('housing_phasor_amplitude', 0.0):.6g} | "
                    f"{motion.get('static_leakage_ratio', 0.0):.4f} | "
                    f"{render['heldout_improvement_over_zero']:.6g} | {render['full_psnr']:.3f} |"
                )
        else:
            lines.extend([
                "| Arm | Seed | Amplitude ratio | Phase error | Static leakage | ARI | IoU | Recovery | Segmentation |",
                "|---|---:|---:|---:|---:|---:|---:|---|---|",
            ])
            for run in runs:
                motion = run["evaluation"]["motion"]
                segmentation = motion["segmentation"]
                lines.append(
                    f"| {run['arm']} | {run['seed']} | {motion['amplitude_ratio']:.3f} | "
                    f"{motion['absolute_phase_error_deg']:.2f}° | {motion['static_leakage_ratio']:.4f} | "
                    f"{segmentation['ari']:.3f} | {segmentation['housing_iou']:.3f} | "
                    f"{motion['recovery_pass']} | {segmentation['segmentation_pass']} |"
                )
        lines.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
