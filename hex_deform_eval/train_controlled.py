"""Run an isolated resolved config through the existing vendored trainer."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import yaml

from . import PACKAGE_ROOT, RUNS_ROOT


def deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolve_config(path: Path, output: Path, iterations: int | None = None) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "base" in raw:
        base_path = (path.parent / raw.pop("base")).resolve()
        base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        raw = deep_merge(base, raw)
    raw.pop("run_name", None)
    raw["ModelParams"]["model_path"] = str(output / "train_out")
    if iterations is not None:
        raw["OptimizationParams"]["iterations"] = iterations
        raw["OptimizationParams"]["coarse_iterations"] = 0
        raw["OptimizationParams"]["densify_until_iter"] = 0
    return raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty training output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    resolved = resolve_config(args.config, args.out, args.iterations)
    resolved_path = args.out / "resolved_config.yaml"
    resolved_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    (args.out / "experiment_config.json").write_text(
        json.dumps({"source_config": str(args.config), "resolved_config": str(resolved_path)}, indent=2) + "\n",
        encoding="utf-8",
    )
    trainer = PACKAGE_ROOT.parent / "orchestrator/pipeline/vendored/cuda/train.py"
    command = [sys.executable, str(trainer), "--configs", str(resolved_path)]
    (args.out / "command.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")
    with (args.out / "train.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code:
        raise SystemExit(return_code)


if __name__ == "__main__":
    main()
