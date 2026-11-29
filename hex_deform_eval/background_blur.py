"""Generate background-blurred training scenes from an accepted ROI artifact."""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from .roi_background import file_sha256, frame_paths, labelled_panel, paths_sha256


GENERATOR_VERSION = "background-blur-v1"


def composite_background_blur(raw: np.ndarray, blend: np.ndarray, sigma: float) -> np.ndarray:
    if raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError("raw must be an HWC color image")
    if blend.shape != raw.shape[:2]:
        raise ValueError("blend shape does not match raw image")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    blurred = cv2.GaussianBlur(raw, (0, 0), sigma)
    blend3 = blend.astype(np.float32)[..., None]
    composited = raw.astype(np.float32) * blend3 + blurred.astype(np.float32) * (1.0 - blend3)
    solid = blend >= 1.0
    composited[solid] = raw[solid]
    return np.clip(np.rint(composited), 0, 255).astype(np.uint8)


def high_frequency_energy(image: np.ndarray, selection: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    if not np.any(selection):
        raise ValueError("Cannot measure high-frequency energy on an empty region")
    return float(np.mean(laplacian[selection] ** 2))


def roi_crop(image: np.ndarray, roi: np.ndarray, padding: int = 24) -> np.ndarray:
    x, y, width, height = cv2.boundingRect(roi.astype(np.uint8))
    x0 = max(0, x - padding)
    y0 = max(0, y - padding)
    x1 = min(image.shape[1], x + width + padding)
    y1 = min(image.shape[0], y + height + padding)
    return image[y0:y1, x0:x1]


def save_blur_preview(path: Path, raw: np.ndarray, processed: np.ndarray, blend: np.ndarray) -> None:
    difference = np.max(np.abs(raw.astype(np.int16) - processed.astype(np.int16)), axis=2)
    difference_heat = cv2.applyColorMap(np.clip(difference * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    blend_heat = cv2.applyColorMap(np.rint(blend * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    raw_crop = roi_crop(raw, (blend >= 1).astype(np.uint8))
    processed_crop = roi_crop(processed, (blend >= 1).astype(np.uint8))
    panels = [
        labelled_panel(raw, "Raw input", (1280, 720)),
        labelled_panel(processed, "Saved background-blurred PNG", (1280, 720)),
        labelled_panel(raw_crop, "Raw protected-region crop", (1280, 720)),
        labelled_panel(processed_crop, "Protected region / transition crop", (1280, 720)),
        labelled_panel(difference_heat, "Absolute difference (display gain 4x)", (1280, 720)),
        labelled_panel(blend_heat, "Protection mask: yellow = raw, purple = blurred", (1280, 720)),
    ]
    sheet = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:4]), np.hstack(panels[4:])])
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])


def write_comparison_frame(raw: np.ndarray, processed: np.ndarray) -> np.ndarray:
    left = labelled_panel(raw, "Raw", (640, 360))
    right = labelled_panel(processed, "Background blur", (640, 360))
    return np.hstack([left, right])


def save_contact_sheet(scene: Path, output: Path, cameras: list[str]) -> None:
    rows = []
    for camera in cameras:
        raw = cv2.imread(str(frame_paths(scene, camera)[0]), cv2.IMREAD_COLOR)
        processed = cv2.imread(str(frame_paths(output, camera)[0]), cv2.IMREAD_COLOR)
        rows.append(write_comparison_frame(raw, processed))
    while len(rows) % 2:
        rows.append(np.full_like(rows[0], 255))
    sheet = np.vstack([np.hstack(rows[index:index + 2]) for index in range(0, len(rows), 2)])
    cv2.imwrite(
        str(output / "preprocessing" / "previews" / "all_cameras_blur.jpg"),
        sheet,
        [cv2.IMWRITE_JPEG_QUALITY, 94],
    )


def copy_scene_metadata(scene: Path, output: Path) -> list[dict[str, str]]:
    def ignore_frames(directory: str, names: list[str]) -> list[str]:
        path = Path(directory)
        if path.parent == scene and path.name.startswith("cam"):
            return [
                name for name in names
                if name.startswith("frame_") and Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]
        return []

    shutil.copytree(scene, output, ignore=ignore_frames, dirs_exist_ok=True)
    records = []
    for path in sorted(scene.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(scene)
        if relative.parts[0].startswith("cam") and path.name.startswith("frame_") and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            continue
        copied = output / relative
        if not copied.is_file() or file_sha256(path) != file_sha256(copied):
            raise AssertionError(f"Metadata copy mismatch: {relative}")
        records.append({"path": relative.as_posix(), "sha256": file_sha256(path)})
    return records


def process_camera(
    scene: Path,
    output: Path,
    camera: str,
    sigma: float,
    source_hashes: dict,
) -> dict:
    paths = frame_paths(scene, camera)
    roi = np.load(output / "roi_masks" / f"{camera}.npy").astype(np.uint8)
    blend = np.load(output / "blend_masks" / f"{camera}.npy").astype(np.float32)
    background = blend == 0
    transition = (blend > 0) & (blend < 1)
    foreground = blend >= 1
    frame_records = []
    foreground_max_difference = 0
    background_difference_sum = 0.0
    transition_difference_sum = 0.0
    background_before = []
    background_after = []
    video_writer = None
    video_frames = 0
    if camera == "cam01":
        video_writer = cv2.VideoWriter(
            str(output / "preprocessing" / "previews" / "cam01_blur.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            10.0,
            (1280, 402),
        )
        if not video_writer.isOpened():
            raise RuntimeError("Could not create cam01 blur comparison video")
    for index, source_path in enumerate(paths):
        raw = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if raw is None:
            raise RuntimeError(f"Could not read {source_path}")
        if blend.shape != raw.shape[:2]:
            raise ValueError(f"ROI shape mismatch in {camera}")
        processed = composite_background_blur(raw, blend, sigma)
        destination = output / camera / f"{source_path.stem}.png"
        if not cv2.imwrite(str(destination), processed, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise RuntimeError(f"Could not write {destination}")
        stored = cv2.imread(str(destination), cv2.IMREAD_COLOR)
        if stored is None:
            raise RuntimeError(f"Could not reload {destination}")
        difference = np.max(np.abs(raw.astype(np.int16) - stored.astype(np.int16)), axis=2)
        foreground_max_difference = max(foreground_max_difference, int(difference[foreground].max(initial=0)))
        background_difference_sum += float(difference[background].mean())
        if np.any(transition):
            transition_difference_sum += float(difference[transition].mean())
        background_before.append(high_frequency_energy(raw, background))
        background_after.append(high_frequency_energy(stored, background))
        frame_records.append({
            "source": source_path.relative_to(scene).as_posix(),
            "derived": destination.relative_to(output).as_posix(),
            "source_sha256": file_sha256(source_path),
            "derived_sha256": file_sha256(destination),
        })
        if index == 0:
            save_blur_preview(
                output / "preprocessing" / "previews" / f"{camera}_blur.jpg",
                raw,
                stored,
                blend,
            )
        if video_writer is not None and index % 3 == 0:
            video_writer.write(write_comparison_frame(raw, stored))
            video_frames += 1
    if video_writer is not None:
        video_writer.release()
    if foreground_max_difference != 0:
        raise AssertionError(f"Protected foreground changed in {camera}: {foreground_max_difference}")
    before_mean = float(np.mean(background_before))
    after_mean = float(np.mean(background_after))
    reduction = 1.0 - after_mean / max(before_mean, 1e-12)
    if reduction <= 0:
        raise AssertionError(f"Background high-frequency energy did not decrease in {camera}")
    return {
        "frames": len(paths),
        "source_frames_sha256": source_hashes[camera],
        "foreground_max_abs_difference": foreground_max_difference,
        "background_mean_abs_difference": background_difference_sum / len(paths),
        "transition_mean_abs_difference": transition_difference_sum / len(paths),
        "background_high_frequency_before": before_mean,
        "background_high_frequency_after": after_mean,
        "background_high_frequency_reduction_fraction": reduction,
        "video_frames": video_frames,
        "frames_manifest": frame_records,
    }


def generate_blur_scene(
    scene: Path,
    roi_root: Path,
    output: Path,
    cameras: list[str],
    sigma: float,
    workers: int = 1,
) -> None:
    roi_manifest = json.loads((roi_root / "manifest.json").read_text(encoding="utf-8"))
    if not str(roi_manifest.get("visual_acceptance", "")).startswith("ACCEPT"):
        raise PermissionError("ROI artifact has not received explicit visual acceptance")
    metadata = copy_scene_metadata(scene, output)
    for directory in ("roi_masks", "blend_masks"):
        (output / directory).mkdir(exist_ok=True)
        for camera in cameras:
            shutil.copy2(roi_root / directory / f"{camera}.npy", output / directory / f"{camera}.npy")
    (output / "preprocessing" / "previews").mkdir(parents=True, exist_ok=True)
    shutil.copy2(roi_root / "manifest.json", output / "preprocessing" / "accepted_roi_manifest.json")
    source_hashes = {
        camera: paths_sha256(frame_paths(scene, camera))
        for camera in cameras
    }
    manifest = {
        "generator": GENERATOR_VERSION,
        "visual_acceptance": "PENDING_USER",
        "training_approved": False,
        "source_scene": str(scene.resolve()),
        "accepted_roi": str(roi_root.resolve()),
        "roi_acceptance": roi_manifest["visual_acceptance"],
        "parameters": {
            "background_gaussian_sigma_px": sigma,
            "image_format": "PNG",
            "png_compression": 1,
            "camera_workers": workers,
        },
        "metadata_files": metadata,
        "cameras": {},
    }

    def record_result(camera: str, stats: dict) -> None:
        frames_manifest = stats.pop("frames_manifest")
        manifest["cameras"][camera] = stats
        (output / "preprocessing" / f"{camera}_frames.json").write_text(
            json.dumps(frames_manifest, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({camera: stats}, indent=2), flush=True)
        (output / "preprocessing" / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    if workers == 1:
        for camera in cameras:
            print(f"[Blur] {camera}", flush=True)
            record_result(camera, process_camera(scene, output, camera, sigma, source_hashes))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(process_camera, scene, output, camera, sigma, source_hashes): camera
                for camera in cameras
            }
            for future in as_completed(futures):
                camera = futures[future]
                record_result(camera, future.result())
    save_contact_sheet(scene, output, cameras)
    (output / "preprocessing" / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def generate_blur_previews(scene: Path, roi_root: Path, output: Path, cameras: list[str], sigma: float) -> None:
    roi_manifest = json.loads((roi_root / "manifest.json").read_text(encoding="utf-8"))
    if not str(roi_manifest.get("visual_acceptance", "")).startswith("ACCEPT"):
        raise PermissionError("ROI artifact has not received explicit visual acceptance")
    (output / "preprocessing" / "previews").mkdir(parents=True, exist_ok=True)
    shutil.copy2(roi_root / "manifest.json", output / "preprocessing" / "accepted_roi_manifest.json")
    manifest = {
        "generator": GENERATOR_VERSION,
        "preview_only": True,
        "visual_acceptance": "PENDING_USER",
        "training_approved": False,
        "source_scene": str(scene.resolve()),
        "accepted_roi": str(roi_root.resolve()),
        "parameters": {"background_gaussian_sigma_px": sigma, "image_format": "PNG", "png_compression": 1},
        "cameras": {},
    }
    for camera in cameras:
        source_path = frame_paths(scene, camera)[0]
        raw = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        blend = np.load(roi_root / "blend_masks" / f"{camera}.npy").astype(np.float32)
        processed = composite_background_blur(raw, blend, sigma)
        destination = output / camera / f"{source_path.stem}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), processed, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise RuntimeError(f"Could not write {destination}")
        stored = cv2.imread(str(destination), cv2.IMREAD_COLOR)
        foreground = blend >= 1
        background = blend == 0
        foreground_difference = int(np.abs(raw.astype(np.int16) - stored.astype(np.int16))[foreground].max(initial=0))
        if foreground_difference != 0:
            raise AssertionError(f"Protected foreground changed in {camera}")
        before = high_frequency_energy(raw, background)
        after = high_frequency_energy(stored, background)
        manifest["cameras"][camera] = {
            "frame": source_path.name,
            "foreground_max_abs_difference": foreground_difference,
            "background_high_frequency_before": before,
            "background_high_frequency_after": after,
            "background_high_frequency_reduction_fraction": 1.0 - after / max(before, 1e-12),
            "source_sha256": file_sha256(source_path),
            "derived_sha256": file_sha256(destination),
        }
        save_blur_preview(output / "preprocessing" / "previews" / f"{camera}_blur.jpg", raw, stored, blend)
    save_contact_sheet(scene, output, cameras)
    (output / "preprocessing" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--roi", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cameras", nargs="+", default=[f"cam{index:02d}" for index in range(1, 11)])
    parser.add_argument("--sigma", type=float, default=16.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    if args.preview_only:
        generate_blur_previews(args.scene, args.roi, args.out, args.cameras, args.sigma)
        return
    generate_blur_scene(args.scene, args.roi, args.out, args.cameras, args.sigma, args.workers)


if __name__ == "__main__":
    main()
