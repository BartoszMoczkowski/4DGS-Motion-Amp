"""Build a machine-readable and Markdown attribution report from actual artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import RUNS_ROOT


def read_result(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def gather(runs: Path) -> dict:
    direct = {}
    for name in (
        "direct_hexplane_short_seed0",
        "direct_hexplane_full_seed0",
        "direct_mlp_short_seed0",
        "direct_mlp_short_seed1",
        "direct_mlp_short_seed0_long20000",
    ):
        result = read_result(runs / name / "result.json")
        if result is not None:
            direct[name] = result["metrics"]
    known_uncorrected = read_result(runs / "known_motion_train15k_seed0/result.json")
    known_corrected = read_result(runs / "known_motion_corrected15k_seed0/result.json")
    known = known_corrected or known_uncorrected
    known_collapsed = read_result(runs / "known_motion_s1b_eval/result.json")
    end_to_end = {}
    for name in ("E0_stock_short20", "E1_native_short20"):
        metrics = read_result(runs / name / "metrics.json")
        if metrics is not None:
            end_to_end[name] = metrics
    return {
        "direct": direct,
        "known_motion": known,
        "known_motion_corrected": known_corrected,
        "known_motion_uncorrected": known_uncorrected,
        "known_motion_collapsed_checkpoint": known_collapsed,
        "end_to_end": end_to_end,
    }


def known_motion_pass(result: dict) -> bool:
    if "results" not in result:
        return bool(result["housing_error_ratio"] < 1.0)
    zero = result["results"]["amp_0"]["mean"]
    full = result["results"]["amp_1"]["mean"]
    return bool(
        result["housing_error_ratio"] < 1.0
        and full["background_l1"] <= zero["background_l1"] * 1.01
        and full["full_psnr"] >= zero["full_psnr"] - 0.1
    )


def verdict(data: dict) -> str:
    direct = data["direct"].get("direct_hexplane_short_seed0")
    known = data["known_motion"]
    end_to_end = data["end_to_end"]
    if direct is None:
        return "INCONCLUSIVE: direct HexPlane result missing"
    if not direct["recovery_pass"]:
        return "DEFORMATION: direct HexPlane fit failed; inspect full/normalization and MLP controls"
    if known is None:
        return "INCONCLUSIVE: HexPlane direct fit passed; known-motion 4DGS oracle pending"
    if not known_motion_pass(known):
        return "4DGS/OBSERVATION: controlled known-motion fit failed the housing/background/PSNR gate"
    if "E1_native_short20" not in end_to_end:
        return "INCONCLUSIVE: both oracles passed; controlled end-to-end result pending"
    if end_to_end["E1_native_short20"]["recovery_pass"]:
        return "TRAINING: controlled native recovery passed; restore stock factors individually"
    return "PHOTOMETRIC OPTIMIZATION: both oracles passed but controlled native recovery failed"


def markdown(data: dict) -> str:
    lines = [
        "# HexPlane / deformation attribution report",
        "",
        f"**Current verdict:** {verdict(data)}",
        "",
        "## Direct deformation oracle",
        "",
        "| Variant | Amplitude ratio | Abs. phase error (deg) | Waveform NRMSE | Recovery pass |",
        "|---|---:|---:|---:|---|",
    ]
    for name, metrics in data["direct"].items():
        lines.append(
            f"| {name} | {metrics['amplitude_ratio']:.4f} | {metrics['absolute_phase_error_deg']:.3f} "
            f"| {metrics['waveform_nrmse']:.4f} | {metrics['recovery_pass']} |"
        )
    lines.extend(["", "## Known-motion 4DGS oracle", ""])
    for label, result in (
        ("Collapsed S1b checkpoint", data["known_motion_collapsed_checkpoint"]),
        ("Uncorrected known-motion fit", data["known_motion_uncorrected"]),
        ("Corrected known-motion checkpoint", data["known_motion_corrected"]),
    ):
        if result is None:
            lines.append(f"- {label}: PENDING")
        else:
            lines.append(
                f"- {label}: housing error ratio {result['housing_error_ratio']:.6f}, "
                f"reduction {result['housing_error_reduction']:.8f}, gate {known_motion_pass(result)}"
            )
    lines.extend(["", "## End-to-end recovery", ""])
    if not data["end_to_end"]:
        lines.append("PENDING")
    for name, metrics in data["end_to_end"].items():
        lines.append(
            f"- {name}: amplitude ratio {metrics['amplitude_ratio']:.4f}, "
            f"phase error {metrics['absolute_phase_error_deg']:.3f} deg, "
            f"static leakage {metrics['static_leakage_ratio']:.4f}, pass {metrics['recovery_pass']}"
        )
    lines.extend(
        [
            "",
            "PSNR and visual quality are guardrails only. A stock-training collapse is not evidence of a fundamental 4DGS representation failure.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=RUNS_ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = args.out or args.runs / "attribution_report"
    output.mkdir(parents=True, exist_ok=True)
    data = gather(args.runs)
    data["verdict"] = verdict(data)
    (output / "report.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (output / "report.md").write_text(markdown(data), encoding="utf-8")
    print(data["verdict"])


if __name__ == "__main__":
    main()
