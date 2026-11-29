"""Create an H.265-compressed, losslessly decoded derivative of an accepted synthetic scene."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cameras", nargs="+", required=True)
    parser.add_argument("--frames", type=int, default=164)
    parser.add_argument("--bitrate", type=int, default=4240000)
    parser.add_argument("--gop", type=int, default=40)
    parser.add_argument("--preset", default="fast")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in (
        "offsets.json", "gt_motion_info.json", "cameras_gt.json", "gt_segmentation.npz",
        "scene_scale.json", "poses_bounds_multipleview.npy", "points3D_multipleview.ply",
    ):
        shutil.copy2(args.scene / name, args.out / name)
    shutil.copytree(args.scene / "motion_masks", args.out / "motion_masks")
    shutil.copytree(args.scene / "sparse_", args.out / "sparse_")
    offsets = json.loads((args.scene / "offsets.json").read_text(encoding="utf-8"))
    fps = float(offsets["fps"])
    for camera in args.cameras:
        destination = args.out / camera
        destination.mkdir()
        artifact_dir = args.out / "_artifacts" / camera
        artifact_dir.mkdir(parents=True)
        encoded = artifact_dir / "h265.mkv"
        encode = [
            args.ffmpeg, "-hide_banner", "-framerate", str(fps),
            "-i", str(args.scene / camera / "frame_%05d.jpg"),
            "-frames:v", str(args.frames), "-c:v", "libx265", "-preset", args.preset,
            "-b:v", str(args.bitrate), "-g", str(args.gop), "-pix_fmt", "yuv420p",
            "-an", str(encoded),
        ]
        result = subprocess.run(encode, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
        (artifact_dir / "encode.log").write_text(result.stdout, encoding="utf-8")
        decode = [
            args.ffmpeg, "-hide_banner", "-i", str(encoded),
            "-frames:v", str(args.frames), "-fps_mode", "passthrough",
            str(destination / "frame_%05d.png"),
        ]
        result = subprocess.run(decode, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
        (artifact_dir / "decode.log").write_text(result.stdout, encoding="utf-8")
        print(f"{camera}: encoded and decoded {args.frames} frames", flush=True)
    manifest = {
        "source_scene": str(args.scene),
        "codec": "H.265",
        "bitrate": args.bitrate,
        "gop": args.gop,
        "fps": fps,
        "frames": args.frames,
        "pixel_format": "yuv420p",
        "decoded_format": "PNG",
        "preset": args.preset,
        "cameras": args.cameras,
    }
    (args.out / "degradation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
