"""Build a versioned short derivative of the accepted W11 v4 scene."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from . import DATA_ROOT, REPO_ROOT

DEFAULT_SCENE = REPO_ROOT / "runs/w11_s1_v4-2da9330d/convert_out/data/multipleview/w11_s1_v4"
DEFAULT_CAPTURE = REPO_ROOT / "assets/w11_s1_v4/capture"
DEFAULT_OUTPUT = DATA_ROOT / "w11_s1_v4_short20"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def housing_mask(capture: Path, camera: str, frame: int) -> np.ndarray:
    stem = f"frame_{frame:05d}"
    segmentation = np.load(capture / camera / f"{stem}_instseg.npy")
    info = json.loads((capture / camera / f"{stem}_instseg_info.json").read_text(encoding="utf-8"))
    labels = info.get("idToLabels", info)
    ids = [
        int(key)
        for key, value in labels.items()
        if "/MovingHousing/mesh_" in str(value)
    ]
    if not ids:
        raise ValueError(f"No MovingHousing mesh labels in {camera} frame {frame}")
    return np.isin(segmentation, ids)


def _copy_root_files(scene: Path, capture: Path, output: Path, frames: int) -> dict[str, str]:
    scene_files = [
        "gt_segmentation.npz",
        "points3D_multipleview.ply",
        "poses_bounds_multipleview.npy",
        "scene_scale.json",
    ]
    capture_files = ["cameras_gt.json", "points3D_gt.ply", "points3D_labels.npy"]
    hashes = {}
    for name in scene_files:
        source = scene / name
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, output / name)
        hashes[f"scene/{name}"] = sha256_file(source)
    for name in capture_files:
        source = capture / name
        if source.is_file():
            shutil.copy2(source, output / name)
            hashes[f"capture/{name}"] = sha256_file(source)
    shutil.copytree(scene / "sparse_", output / "sparse_")

    offsets = json.loads((scene / "offsets.json").read_text(encoding="utf-8"))
    hashes["scene/offsets.json"] = sha256_file(scene / "offsets.json")
    offsets["frame_count"] = frames
    offsets["duration_s"] = (frames - 1) / float(offsets["fps"])
    offsets["subset_provenance"] = {
        "source_scene": str(scene),
        "first_frame": 1,
        "last_frame": frames,
        "original_frame_count": 164,
    }
    (output / "offsets.json").write_text(json.dumps(offsets, indent=2) + "\n", encoding="utf-8")

    motion = json.loads((capture / "gt_motion_info.json").read_text(encoding="utf-8"))
    hashes["capture/gt_motion_info.json"] = sha256_file(capture / "gt_motion_info.json")
    motion["frame_count"] = frames
    motion["subset_provenance"] = offsets["subset_provenance"]
    (output / "gt_motion_info.json").write_text(json.dumps(motion, indent=2) + "\n", encoding="utf-8")
    return hashes


def build_subset(scene: Path, capture: Path, output: Path, frames: int = 20) -> dict:
    if frames not in {20, 164}:
        raise ValueError("This diagnostic supports the preregistered 20-frame and full 164-frame scenes")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing subset: {output}")
    if not scene.is_dir() or not capture.is_dir():
        raise FileNotFoundError("Both source scene and capture must exist")

    output.mkdir(parents=True)
    hashes = _copy_root_files(scene, capture, output, frames)
    coverage = {}
    image_count = 0
    for camera_index in range(1, 11):
        camera = f"cam{camera_index:02d}"
        (output / camera).mkdir()
        mask_dir = output / "motion_masks" / camera
        mask_dir.mkdir(parents=True)
        coverage[camera] = {}
        for frame in range(1, frames + 1):
            name = f"frame_{frame:05d}.jpg"
            source_image = scene / camera / name
            if not source_image.is_file():
                raise FileNotFoundError(source_image)
            shutil.copy2(source_image, output / camera / name)
            image_count += 1

            mask = housing_mask(capture, camera, frame)
            pixels = int(mask.sum())
            if pixels <= 0:
                raise ValueError(f"Empty housing mask: {camera} frame {frame}")
            Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(
                mask_dir / f"frame_{frame:05d}.png", optimize=True
            )
            coverage[camera][str(frame)] = pixels

    manifest = {
        "schema_version": 1,
        "scene": f"w11_s1_v4_{'short20' if frames == 20 else 'full164'}",
        "frame_count": frames,
        "cameras": 10,
        "image_count": image_count,
        "source_scene": str(scene),
        "source_capture": str(capture),
        "source_hashes": hashes,
        "housing_mask_pixels": coverage,
    }
    (output / "subset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--capture", type=Path, default=DEFAULT_CAPTURE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--frames", type=int, default=20)
    args = parser.parse_args()
    manifest = build_subset(args.scene, args.capture, args.out, args.frames)
    print(json.dumps({"out": str(args.out), "images": manifest["image_count"]}, indent=2))


if __name__ == "__main__":
    main()
