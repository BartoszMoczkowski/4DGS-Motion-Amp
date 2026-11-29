"""Run matched filtered-loss experiments without overwriting completed runs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import REPO_ROOT, RUNS_ROOT
from .filtered_loss import FILTER_ARMS


def scene_spec(name: str) -> dict:
    if name in {"original", "h265"}:
        scene = REPO_ROOT / "hex_deform_eval/data/w11_s1_v4_full164" if name == "original" else RUNS_ROOT / "w11_s1_v4_h265_4240k_full"
        return {
            "name": name,
            "kind": "synthetic",
            "scene": scene,
            "config": RUNS_ROOT / "C2_full164_best30k/resolved_config.yaml",
            "model_path": RUNS_ROOT / "C2_full164_best30k/train_out",
            "load_iteration": 30000,
        }
    if name == "real":
        return {
            "name": name,
            "kind": "real",
            "scene": REPO_ROOT / "data/multipleview/turbine_r1_missing_6",
            "config": REPO_ROOT / "runs/turbine_r1_missing_6_w1_e1a-5c67daa2/train_default_arguments_bridge.py",
            "model_path": REPO_ROOT / "runs/turbine_r1_missing_6_w1_e1a-5c67daa2/train_out",
            "load_iteration": 15000,
        }
    raise ValueError(f"Unknown scene: {name}")


def run_logged(command: list[str], log_path: Path) -> None:
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code:
        raise RuntimeError(f"Command failed with exit code {return_code}; see {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", choices=["original", "h265", "real"], required=True)
    parser.add_argument("--arms", nargs="+", choices=FILTER_ARMS, default=list(FILTER_ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[6666])
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--render-limit", type=int, default=40)
    parser.add_argument("--holdout-cameras", nargs="*", default=[])
    parser.add_argument("--out-root", type=Path, default=RUNS_ROOT / "filtered_loss")
    args = parser.parse_args()
    summary = {"runs": []}
    for scene_name in args.scenes:
        spec = scene_spec(scene_name)
        for arm in args.arms:
            for seed in args.seeds:
                run = args.out_root / scene_name / arm / f"seed{seed}"
                evaluation_path = run / "evaluation.json"
                result_path = run / "result.json"
                previous_result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else None
                completed = evaluation_path.is_file() and previous_result is not None and previous_result["iterations"] >= args.iterations
                if completed:
                    print(f"Skipping completed {run}", flush=True)
                else:
                    run.mkdir(parents=True, exist_ok=True)
                    train_command = [
                        sys.executable, "-m", "hex_deform_eval.filtered_training",
                        "--scene", str(spec["scene"]), "--config", str(spec["config"]),
                        "--model-path", str(spec["model_path"]), "--load-iteration", str(spec["load_iteration"]),
                        "--arm", arm, "--out", str(run), "--iterations", str(args.iterations), "--seed", str(seed),
                    ]
                    if args.holdout_cameras:
                        train_command += ["--holdout-cameras", *args.holdout_cameras]
                    if (run / "training_checkpoint.pth").is_file() and (
                        previous_result is None or previous_result["iterations"] < args.iterations
                    ):
                        train_command.append("--resume")
                    if previous_result is None or previous_result["iterations"] < args.iterations:
                        print(f"Training {scene_name}/{arm}/seed{seed}", flush=True)
                        run_logged(train_command, run / "train.log")
                    eval_command = [
                        sys.executable, "-m", "hex_deform_eval.filtered_evaluation",
                        "--run", str(run), "--scene", str(spec["scene"]), "--kind", spec["kind"],
                        "--render-limit", str(args.render_limit),
                    ]
                    run_logged(eval_command, run / "evaluation.log")
                result = json.loads((run / "result.json").read_text(encoding="utf-8"))
                evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
                summary["runs"].append({
                    "scene": scene_name,
                    "arm": arm,
                    "seed": seed,
                    "run": str(run),
                    "training_summary": result["summary"],
                    "evaluation": evaluation,
                })
                args.out_root.mkdir(parents=True, exist_ok=True)
                (args.out_root / "experiment_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"completed_runs": len(summary["runs"])}, indent=2), flush=True)


if __name__ == "__main__":
    main()
