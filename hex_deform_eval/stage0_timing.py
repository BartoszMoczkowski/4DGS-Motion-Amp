"""Populate exact per-frame physical timestamps (frame_times_s) from sync_manifest.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def populate_frame_times_from_sync_manifest(
    offsets_path: Path,
    sync_manifest_path: Path,
    write: bool = True,
) -> dict:
    """Add per-frame anchored physical timestamps (`frame_times_s`) to `offsets.json`.

    Each camera `c` and instant `i` gets:
        t_phys(c, i) = (instants[i]["ntp_unix"] - t0) + instants[i]["frames"][c]["residual_ms"] / 1000.0
    where `t0` is the reference camera's timestamp at instant 0, so `frame_times_s[ref_cam][0] == 0.0`.
    All existing keys and values in `offsets.json` are preserved untouched.
    """
    offsets = json.loads(offsets_path.read_text(encoding="utf-8"))
    manifest = json.loads(sync_manifest_path.read_text(encoding="utf-8"))

    instants = manifest.get("instants")
    if not isinstance(instants, list) or not instants:
        raise ValueError(f"sync_manifest {sync_manifest_path} contains no instants")

    expected_frames = int(offsets["frame_count"])
    if len(instants) != expected_frames:
        raise ValueError(
            f"sync_manifest instants count ({len(instants)}) != offsets.json frame_count ({expected_frames})"
        )

    ref_cam = str(offsets.get("reference_camera", "cam01"))
    if ref_cam not in instants[0].get("frames", {}):
        raise ValueError(f"Reference camera {ref_cam!r} missing from sync_manifest instant 0")

    t0 = float(instants[0]["ntp_unix"]) + float(instants[0]["frames"][ref_cam]["residual_ms"]) / 1000.0

    frame_times_s: dict[str, list[float]] = {}
    for cam in offsets["offsets_s"]:
        series: list[float] = []
        for idx, row in enumerate(instants):
            frames_map = row.get("frames", {})
            if cam not in frames_map:
                raise ValueError(f"Camera {cam!r} missing at instant {idx} in {sync_manifest_path}")
            t_val = (float(row["ntp_unix"]) - t0) + float(frames_map[cam]["residual_ms"]) / 1000.0
            if not (t_val == t_val and abs(t_val) != float("inf")):
                raise ValueError(f"Non-finite timestamp for {cam!r} at instant {idx}: {t_val}")
            if series and t_val < series[-1]:
                raise ValueError(
                    f"Non-monotonic timestamp for {cam!r} at instant {idx}: {t_val} < {series[-1]}"
                )
            series.append(t_val)
        frame_times_s[cam] = series

    frame_times_s[ref_cam][0] = 0.0
    offsets["frame_times_s"] = frame_times_s
    if write:
        offsets_path.write_text(json.dumps(offsets, indent=2) + "\n", encoding="utf-8")
    return offsets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offsets", type=Path, required=True)
    parser.add_argument("--sync-manifest", type=Path, required=True)
    args = parser.parse_args()
    updated = populate_frame_times_from_sync_manifest(args.offsets, args.sync_manifest, write=True)
    cams = list(updated["frame_times_s"].keys())
    n_frames = len(updated["frame_times_s"][cams[0]]) if cams else 0
    print(f"Updated {args.offsets} with frame_times_s for {len(cams)} cameras x {n_frames} frames")


if __name__ == "__main__":
    main()
