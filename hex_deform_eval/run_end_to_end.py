"""Run isolated end-to-end arms sequentially, including exports and metrics."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from . import PACKAGE_ROOT


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default="E1,E0", help="Ordered subset of E1,E0")
    args = parser.parse_args()
    root = PACKAGE_ROOT
    configurations = {
        "E0": ("stock_short20.yaml", "E0_stock_short20"),
        "E1": ("native_short20.yaml", "E1_native_short20"),
    }
    requested = [name.strip() for name in args.arms.split(",") if name.strip()]
    if not requested or any(name not in configurations for name in requested):
        raise ValueError("--arms must be an ordered subset of E1,E0")
    for name in requested:
        config_name, run_name = configurations[name]
        config = root / "configs" / config_name
        output = root / "runs" / run_name
        scene = root / "data/w11_s1_v4_short20"
        run([sys.executable, "-m", "hex_deform_eval.train_controlled", "--config", str(config), "--out", str(output)])
        resolved = output / "resolved_config.yaml"
        model = output / "train_out"
        trajectories = output / "trajectories.npz"
        run([
            sys.executable,
            "-m",
            "hex_deform_eval.export_trajectories",
            "--scene",
            str(scene),
            "--config",
            str(resolved),
            "--model",
            str(model),
            "--iteration",
            "15000",
            "--out",
            str(trajectories),
        ])
        run([
            sys.executable,
            "-m",
            "hex_deform_eval.evaluate",
            str(trajectories),
            "--scene",
            str(scene),
            "--out",
            str(output / "metrics.json"),
        ])


if __name__ == "__main__":
    main()
