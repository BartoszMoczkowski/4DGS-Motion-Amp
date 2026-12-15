"""Host-side helper to run standalone pose_recovery scripts inside the CUDA Docker image.

Avoids any dependency on ``orchestrator/`` while reusing the already-built
``4dgs-motion-amp-cuda:latest`` image containing ``diff_gaussian_rasterization``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = "4dgs-motion-amp-cuda:latest"


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python pose_recovery/run_in_docker.py <script_under_pose_recovery.py> [args...]")
        return 2

    script_rel = sys.argv[1]
    extra_args = sys.argv[2:]
    container_script = f"/workspace/pose_recovery/{script_rel}"

    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--shm-size=8g",
        "-e",
        "PYTHONPATH=/workspace",
        "-w",
        "/workspace",
        "-v",
        f"{REPO_ROOT}:/workspace",
        DEFAULT_IMAGE,
        "/opt/build/.venv/bin/python",
        container_script,
        *extra_args,
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
