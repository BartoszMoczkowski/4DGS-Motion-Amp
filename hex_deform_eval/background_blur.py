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


GENERATOR_VERSION = "background-blur-v2"


def composite_with_background(raw: np.ndarray, background_image: np.ndarray, blend: np.ndarray) -> np.ndarray:
    if raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError("raw must be an HWC color image")
    if background_image.shape != raw.shape:
        raise ValueError("background_image shape does not match raw image")
    if blend.shape != raw.shape[:2]:
        raise ValueError("blend shape does not match raw image")
    blend3 = blend.astype(np.float32)[..., None]
    composited = raw.astype(np.float32) * blend3 + background_image.astype(np.float32) * (1.0 - blend3)
    solid = blend >= 1.0
    composited[solid] = raw[solid]
    return np.clip(np.rint(composited), 0, 255).astype(np.uint8)


def composite_background_blur(raw: np.ndarray, blend: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    blurred = cv2.GaussianBlur(raw, (0, 0), sigma)
    return composite_with_background(raw, blurred, blend)


def temporal_median_blurred(frames_blurred: list[np.ndarray]) -> np.ndarray:
    if not frames_blurred:
        raise ValueError("frames_blurred must be non-empty")
    if len(frames_blurred) == 1:
        return frames_blurred[0]
    if len(frames_blurred) == 5:
        a, b, c, d, e = frames_blurred
        a1, b1 = cv2.min(a, b), cv2.max(a, b)
        c1, d1 = cv2.min(c, d), cv2.max(c, d)
        c2 = cv2.max(a1, c1)
        b2 = cv2.min(b1, d1)
        mn, mx = cv2.min(b2, c2), cv2.max(b2, c2)
        return cv2.min(mx, cv2.max(mn, e))
    stack = np.stack(frames_blurred, axis=0)
    mid = len(frames_blurred) // 2
    return np.partition(stack, mid, axis=0)[mid]


def build_clamped_window_indices(index: int, total: int, window: int) -> list[int]:
    if total < 1:
        raise ValueError("total must be >= 1")
    if window < 1 or window % 2 == 0:
        raise ValueError("temporal window must be an odd positive integer")
    half = window // 2
    return [min(max(index + offset, 0), total - 1) for offset in range(-half, half + 1)]


def _iter_blurred_composite_frames(
    paths: list[Path],
    blend: np.ndarray,
    sigma: float,
    temporal_window: int = 1,
):
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    total = len(paths)
    half = temporal_window // 2
    raw_buf: dict[int, np.ndarray] = {}
    blur_buf: dict[int, np.ndarray] = {}
    for index in range(total):
        win_indices = build_clamped_window_indices(index, total, temporal_window)
        for wi in win_indices:
            if wi not in raw_buf:
                img = cv2.imread(str(paths[wi]), cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError(f"Could not read {paths[wi]}")
                if blend.shape != img.shape[:2]:
                    raise ValueError(f"ROI shape mismatch for {paths[wi]}")
                raw_buf[wi] = img
            if wi not in blur_buf:
                blur_buf[wi] = cv2.GaussianBlur(raw_buf[wi], (0, 0), sigma)
        bg_image = temporal_median_blurred([blur_buf[wi] for wi in win_indices])
        raw = raw_buf[index]
        processed = composite_with_background(raw, bg_image, blend)
        yield index, paths[index], raw, processed
        min_keep = max(0, index + 1 - half)
        for stale in [k for k in raw_buf if k < min_keep]:
            raw_buf.pop(stale, None)
            blur_buf.pop(stale, None)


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


def _open_comparison_video(path: Path) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (1280, 402),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create blur comparison video: {path}")
    return writer


def _save_temporal_extrema_sheet(
    path: Path,
    std_raw: np.ndarray,
    std_proc: np.ndarray,
    range_raw: np.ndarray,
    range_proc: np.ndarray,
    bg_std_reduction: float,
    roi_std_ratio: float,
) -> None:
    vmax_std = max(float(np.percentile(std_raw, 99.5)), 1e-3)
    vmax_rng = max(float(np.percentile(range_raw, 99.5)), 1e-3)

    def to_inferno(arr: np.ndarray, vmax: float) -> np.ndarray:
        norm = np.clip(arr / vmax, 0.0, 1.0)
        return cv2.applyColorMap(np.rint(norm * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)

    p1 = labelled_panel(to_inferno(std_raw, vmax_std), "Raw temporal std (261 frames)", (1280, 720))
    p2 = labelled_panel(
        to_inferno(std_proc, vmax_std),
        f"Filtered temporal std (ROI ratio={roi_std_ratio:.3f}, BG red={100*bg_std_reduction:.1f}%)",
        (1280, 720),
    )
    p3 = labelled_panel(
        to_inferno(np.clip(std_raw - std_proc, 0.0, None), vmax_std),
        "Temporal std reduction (raw - filtered)",
        (1280, 720),
    )
    rng_pair = np.hstack([
        cv2.resize(to_inferno(range_raw, vmax_rng), (640, 720), interpolation=cv2.INTER_AREA),
        cv2.resize(to_inferno(range_proc, vmax_rng), (640, 720), interpolation=cv2.INTER_AREA),
    ])
    p4 = labelled_panel(rng_pair, "Max-minus-min range: raw (left) vs filtered (right)", (1280, 720))
    sheet = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def _resolve_duration_s(scene: Path, n_frames: int, fallback_fps: float = 20.004025315610498) -> float:
    offsets_path = scene / "offsets.json"
    if offsets_path.is_file():
        meta = json.loads(offsets_path.read_text(encoding="utf-8"))
        if "duration_s" in meta and float(meta["duration_s"]) > 0:
            return float(meta["duration_s"])
        if "fps" in meta and float(meta["fps"]) > 0:
            return float(n_frames) / float(meta["fps"])
    return float(n_frames) / fallback_fps


def compute_cam_temporal_qa(
    scene: Path,
    output: Path,
    camera: str,
    blend: np.ndarray,
    sigma: float,
    temporal_window: int,
    frequency_hz: float = 5.690745121784875,
    preview_scale: float = 0.25,
) -> dict:
    paths = frame_paths(scene, camera)
    total = len(paths)
    h_full, w_full = blend.shape
    w_s = max(1, int(round(w_full * preview_scale)))
    h_s = max(1, int(round(h_full * preview_scale)))

    blend_s = cv2.resize(blend.astype(np.float32), (w_s, h_s), interpolation=cv2.INTER_AREA)
    fg_full = blend >= 1.0
    fg_s = blend_s >= 0.999
    bg_s = blend_s <= 0.001

    raw_stack = np.empty((total, h_s, w_s), dtype=np.float32)
    proc_stack = np.empty((total, h_s, w_s), dtype=np.float32)
    foreground_max_diff = 0
    video_frames = 0
    writer = _open_comparison_video(output / "preprocessing" / "previews" / f"{camera}_blur.mp4")
    try:
        for index, _, raw, processed in _iter_blurred_composite_frames(paths, blend, sigma, temporal_window):
            diff = np.max(np.abs(raw.astype(np.int16) - processed.astype(np.int16)), axis=2)
            foreground_max_diff = max(foreground_max_diff, int(diff[fg_full].max(initial=0)))

            raw_gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            proc_gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
            raw_stack[index] = cv2.resize(raw_gray, (w_s, h_s), interpolation=cv2.INTER_AREA).astype(np.float32)
            proc_stack[index] = cv2.resize(proc_gray, (w_s, h_s), interpolation=cv2.INTER_AREA).astype(np.float32)

            if index % 3 == 0:
                writer.write(write_comparison_frame(raw, processed))
                video_frames += 1
    finally:
        writer.release()

    if foreground_max_diff != 0:
        raise AssertionError(f"Protected foreground changed in {camera} during temporal QA: {foreground_max_diff}")

    std_raw = np.std(raw_stack, axis=0)
    std_proc = np.std(proc_stack, axis=0)
    range_raw = raw_stack.max(axis=0) - raw_stack.min(axis=0)
    range_proc = proc_stack.max(axis=0) - proc_stack.min(axis=0)

    fg_std_raw = float(std_raw[fg_s].mean())
    fg_std_proc = float(std_proc[fg_s].mean())
    bg_std_raw = float(std_raw[bg_s].mean())
    bg_std_proc = float(std_proc[bg_s].mean())
    roi_std_ratio = fg_std_proc / max(fg_std_raw, 1e-12)
    bg_std_reduction = 1.0 - bg_std_proc / max(bg_std_raw, 1e-12)

    duration_s = _resolve_duration_s(scene, total)
    f0 = int(round(frequency_hz * duration_s))
    n_bins = total // 2 + 1
    b_lo, b_hi = max(1, f0 - 2), min(n_bins - 1, f0 + 2)
    target_bins = list(range(b_lo, b_hi + 1))

    def band_energy(stack_2d: np.ndarray) -> float:
        centered = stack_2d - stack_2d.mean(axis=0, keepdims=True)
        fft = np.fft.rfft(centered, axis=0)
        return float((np.abs(fft[b_lo:b_hi + 1]) ** 2).mean())

    fg_band_raw = band_energy(raw_stack[:, fg_s])
    fg_band_proc = band_energy(proc_stack[:, fg_s])
    bg_band_raw = band_energy(raw_stack[:, bg_s])
    bg_band_proc = band_energy(proc_stack[:, bg_s])

    _save_temporal_extrema_sheet(
        output / "preprocessing" / "previews" / f"{camera}_temporal_extrema.jpg",
        std_raw,
        std_proc,
        range_raw,
        range_proc,
        bg_std_reduction,
        roi_std_ratio,
    )

    return {
        "camera": camera,
        "clip_frames": total,
        "duration_s": duration_s,
        "frequency_hz": frequency_hz,
        "target_bins": target_bins,
        "preview_scale": preview_scale,
        "foreground_max_abs_difference_all_frames": foreground_max_diff,
        "roi_temporal_std_raw": fg_std_raw,
        "roi_temporal_std_filtered": fg_std_proc,
        "roi_temporal_std_ratio": roi_std_ratio,
        "bg_temporal_std_raw": bg_std_raw,
        "bg_temporal_std_filtered": bg_std_proc,
        "bg_temporal_std_reduction_fraction": bg_std_reduction,
        "roi_target_band_retention_ratio": fg_band_proc / max(fg_band_raw, 1e-12),
        "bg_target_band_attenuation_fraction": 1.0 - bg_band_proc / max(bg_band_raw, 1e-12),
        "video_frames": video_frames,
    }


def process_camera(
    scene: Path,
    output: Path,
    camera: str,
    sigma: float,
    source_hashes: dict,
    temporal_window: int = 1,
) -> dict:
    paths = frame_paths(scene, camera)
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
    video_writer = _open_comparison_video(output / "preprocessing" / "previews" / f"{camera}_blur.mp4") if camera == "cam01" else None
    video_frames = 0
    try:
        for index, source_path, raw, processed in _iter_blurred_composite_frames(paths, blend, sigma, temporal_window):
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
    finally:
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
    temporal_window: int = 1,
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
            "temporal_median_window": temporal_window,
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
            record_result(camera, process_camera(scene, output, camera, sigma, source_hashes, temporal_window))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(process_camera, scene, output, camera, sigma, source_hashes, temporal_window): camera
                for camera in cameras
            }
            for future in as_completed(futures):
                camera = futures[future]
                record_result(camera, future.result())
    save_contact_sheet(scene, output, cameras)
    (output / "preprocessing" / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def generate_blur_previews(
    scene: Path,
    roi_root: Path,
    output: Path,
    cameras: list[str],
    sigma: float,
    temporal_window: int = 1,
    allow_pending_roi_preview: bool = False,
) -> None:
    roi_manifest = json.loads((roi_root / "manifest.json").read_text(encoding="utf-8"))
    roi_acceptance = str(roi_manifest.get("visual_acceptance", ""))
    if not roi_acceptance.startswith("ACCEPT") and not allow_pending_roi_preview:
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
        "roi_acceptance": roi_acceptance,
        "parameters": {
            "background_gaussian_sigma_px": sigma,
            "temporal_median_window": temporal_window,
            "image_format": "PNG",
            "png_compression": 1,
        },
        "cameras": {},
    }
    for camera in cameras:
        paths = frame_paths(scene, camera)
        win_indices = build_clamped_window_indices(0, len(paths), temporal_window)
        unique_blurred: dict[int, np.ndarray] = {}
        raw0 = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
        if raw0 is None:
            raise RuntimeError(f"Could not read {paths[0]}")
        blend = np.load(roi_root / "blend_masks" / f"{camera}.npy").astype(np.float32)
        for wi in win_indices:
            if wi not in unique_blurred:
                frame_img = raw0 if wi == 0 else cv2.imread(str(paths[wi]), cv2.IMREAD_COLOR)
                if frame_img is None:
                    raise RuntimeError(f"Could not read {paths[wi]}")
                unique_blurred[wi] = cv2.GaussianBlur(frame_img, (0, 0), sigma)
        bg0 = temporal_median_blurred([unique_blurred[wi] for wi in win_indices])
        processed = composite_with_background(raw0, bg0, blend)
        source_path = paths[0]
        destination = output / camera / f"{source_path.stem}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), processed, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise RuntimeError(f"Could not write {destination}")
        stored = cv2.imread(str(destination), cv2.IMREAD_COLOR)
        foreground = blend >= 1
        background = blend == 0
        foreground_difference = int(np.abs(raw0.astype(np.int16) - stored.astype(np.int16))[foreground].max(initial=0))
        if foreground_difference != 0:
            raise AssertionError(f"Protected foreground changed in {camera}")
        before = high_frequency_energy(raw0, background)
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
        save_blur_preview(output / "preprocessing" / "previews" / f"{camera}_blur.jpg", raw0, stored, blend)
    save_contact_sheet(scene, output, cameras)
    if "cam01" in cameras:
        cam01_blend = np.load(roi_root / "blend_masks" / "cam01.npy").astype(np.float32)
        manifest["cam01_temporal_qa"] = compute_cam_temporal_qa(
            scene, output, "cam01", cam01_blend, sigma, temporal_window
        )
    (output / "preprocessing" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--roi", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cameras", nargs="+", default=[f"cam{index:02d}" for index in range(1, 11)])
    parser.add_argument("--sigma", type=float, default=16.0)
    parser.add_argument("--temporal-median-window", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--allow-pending-roi-preview", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if args.temporal_median_window < 1 or args.temporal_median_window % 2 == 0:
        raise ValueError("--temporal-median-window must be an odd integer >= 1")
    if args.allow_pending_roi_preview and not args.preview_only:
        raise ValueError("--allow-pending-roi-preview is only valid with --preview-only")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    if args.preview_only:
        generate_blur_previews(
            args.scene,
            args.roi,
            args.out,
            args.cameras,
            args.sigma,
            temporal_window=args.temporal_median_window,
            allow_pending_roi_preview=args.allow_pending_roi_preview,
        )
        return
    generate_blur_scene(
        args.scene,
        args.roi,
        args.out,
        args.cameras,
        args.sigma,
        args.workers,
        temporal_window=args.temporal_median_window,
    )


if __name__ == "__main__":
    main()
