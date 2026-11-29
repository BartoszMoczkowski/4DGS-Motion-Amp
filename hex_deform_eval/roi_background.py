"""Build conservative turbine ROIs from dense flow and existing temporal evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .real_observability import camera_times, roi_mask


GENERATOR_VERSION = "roi-background-v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paths_sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def frame_paths(scene: Path, camera: str) -> list[Path]:
    paths = sorted((scene / camera).glob("frame_*.jpg"))
    if not paths:
        paths = sorted((scene / camera).glob("frame_*.png"))
    if not paths:
        raise FileNotFoundError(f"No frames found for {camera} in {scene}")
    return paths


def load_normalized_frames(paths: list[Path], scale: float) -> list[np.ndarray]:
    if not 0 < scale <= 1:
        raise ValueError("scale must be in (0, 1]")
    frames = []
    medians = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Could not read {path}")
        if scale != 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames.append(image.astype(np.float32))
        medians.append(float(np.median(image)))
    reference = float(np.median(medians))
    return [np.clip(frame + reference - median, 0, 255) for frame, median in zip(frames, medians)]


def temporal_projection(times: np.ndarray, frequency: float) -> np.ndarray:
    times = np.asarray(times, dtype=np.float64)
    design = np.stack(
        [np.ones_like(times), np.cos(2 * np.pi * frequency * times), np.sin(2 * np.pi * frequency * times)],
        axis=1,
    )
    return np.linalg.pinv(design)


def fit_flow_phasors(
    flow: np.ndarray, times: np.ndarray, frequency: float, offband_frequency: float
) -> tuple[np.ndarray, np.ndarray]:
    flow = np.asarray(flow, dtype=np.float64)
    if flow.ndim != 4 or flow.shape[-1] != 2:
        raise ValueError("flow must have shape [N,H,W,2]")
    if len(flow) != len(times):
        raise ValueError("flow and times must have matching lengths")
    flat = flow.reshape(len(flow), -1, 2)
    target = np.einsum("kn,npc->kpc", temporal_projection(times, frequency), flat)
    offband = np.einsum("kn,npc->kpc", temporal_projection(times, offband_frequency), flat)
    target_amplitude = np.linalg.norm(np.linalg.norm(target[1:], axis=0), axis=-1).reshape(flow.shape[1:3])
    offband_amplitude = np.linalg.norm(np.linalg.norm(offband[1:], axis=0), axis=-1).reshape(flow.shape[1:3])
    return target_amplitude, offband_amplitude


def consistent_flow(previous: np.ndarray, following: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = cv2.calcOpticalFlowFarneback(previous, following, None, 0.5, 3, 25, 3, 7, 1.5, 0)
    backward = cv2.calcOpticalFlowFarneback(following, previous, None, 0.5, 3, 25, 3, 7, 1.5, 0)
    grid = np.stack(
        np.meshgrid(np.arange(forward.shape[1], dtype=np.float32), np.arange(forward.shape[0], dtype=np.float32)),
        axis=-1,
    )
    endpoints = grid + forward
    sampled_backward = cv2.remap(
        backward,
        endpoints[..., 0],
        endpoints[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    fb_error = np.linalg.norm(forward + sampled_backward, axis=2)
    magnitude = np.linalg.norm(forward, axis=2)
    valid = np.isfinite(forward).all(axis=2) & np.isfinite(fb_error) & (fb_error <= 0.5) & (magnitude <= 20)
    confidence = np.where(valid, np.exp(-fb_error), 0.0).astype(np.float32)
    weighted = forward * confidence[..., None]
    return weighted.astype(np.float32), magnitude.astype(np.float32), valid


def compute_flow_evidence(
    frames: list[np.ndarray],
    times: np.ndarray,
    frequency: float,
    offband_frequency: float = 2.0,
    pair_steps: tuple[int, ...] = (1, 2),
    pair_stride: int = 4,
    prior: np.ndarray | None = None,
) -> dict[str, np.ndarray | list[int]]:
    if len(frames) < 5:
        raise ValueError("At least five frames are required")
    if len(frames) != len(times):
        raise ValueError("frames and times must have matching lengths")
    if pair_stride < 1:
        raise ValueError("pair_stride must be positive")
    pairs = [(index, index + step) for step in pair_steps for index in range(0, len(frames) - step, pair_stride)]
    if len(pairs) < 3:
        raise ValueError("At least three frame pairs are required")
    pair_times = np.asarray([(times[first] + times[second]) / 2 for first, second in pairs])
    target_projection = temporal_projection(pair_times, frequency)
    offband_projection = temporal_projection(pair_times, offband_frequency)
    shape = frames[0].shape
    target_coefficients = np.zeros((3, *shape, 2), dtype=np.float64)
    offband_coefficients = np.zeros((3, *shape, 2), dtype=np.float64)
    energy_samples = []
    valid_samples = []
    representative_flow = np.zeros((*shape, 2), dtype=np.float32)
    representative_score = -1.0
    representative_pair = [0, 0]
    for pair_index, (first, second) in enumerate(pairs):
        flow, magnitude, valid = consistent_flow(frames[first], frames[second])
        magnitude[~valid] = np.nan
        energy_samples.append(magnitude.astype(np.float16))
        valid_samples.append(valid)
        flat = flow.reshape(-1, 2).astype(np.float64)
        target_coefficients += target_projection[:, pair_index, None, None, None] * flat[None, None, :, :].reshape(1, *shape, 2)
        offband_coefficients += offband_projection[:, pair_index, None, None, None] * flat[None, None, :, :].reshape(1, *shape, 2)
        score_region = prior > 0.05 if prior is not None and np.any(prior > 0.05) else np.ones(shape, dtype=bool)
        score = float(np.nanmedian(magnitude[score_region])) if np.any(valid & score_region) else 0.0
        if score > representative_score:
            representative_score = score
            representative_flow = flow
            representative_pair = [first, second]
    target_amplitude = np.linalg.norm(np.linalg.norm(target_coefficients[1:], axis=0), axis=-1)
    offband_amplitude = np.linalg.norm(np.linalg.norm(offband_coefficients[1:], axis=0), axis=-1)
    with np.errstate(all="ignore"):
        energy = np.nanmedian(np.stack(energy_samples).astype(np.float32), axis=0)
    energy = np.nan_to_num(energy, nan=0.0, posinf=0.0, neginf=0.0)
    valid_fraction = np.mean(np.stack(valid_samples), axis=0, dtype=np.float32)
    return {
        "energy": energy,
        "target": target_amplitude.astype(np.float32),
        "offband": offband_amplitude.astype(np.float32),
        "valid_fraction": valid_fraction,
        "representative_flow": representative_flow,
        "representative_pair": representative_pair,
        "pair_count": len(pairs),
    }


def robust_scale(values: np.ndarray, selection: np.ndarray, percentile: float = 99.0) -> float:
    selected = np.asarray(values)[selection & np.isfinite(values)]
    if selected.size == 0:
        selected = np.asarray(values)[np.isfinite(values)]
    if selected.size == 0:
        return 1.0
    return max(float(np.percentile(selected, percentile)), 1e-8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(np.uint8), 1)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 2)
    holes = flood == 0
    return ((padded == 1) | holes)[1:-1, 1:-1].astype(np.uint8)


def refine_roi(roi: np.ndarray, closing_radius_px: int = 48) -> np.ndarray:
    roi = np.asarray(roi, dtype=np.uint8)
    if closing_radius_px <= 0:
        return roi.copy()
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * closing_radius_px + 1, 2 * closing_radius_px + 1)
    )
    closed = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, kernel)
    return np.maximum(roi, fill_holes(closed)).astype(np.uint8)


def convex_hull_roi(roi: np.ndarray) -> np.ndarray:
    roi = np.asarray(roi, dtype=np.uint8)
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = np.concatenate(contours, axis=0) if contours else np.empty((0, 1, 2), dtype=np.int32)
    if len(points) < 3:
        return roi.copy()
    hull = cv2.convexHull(points)
    filled = np.zeros_like(roi)
    cv2.fillConvexPoly(filled, hull, 1)
    return np.maximum(roi, filled).astype(np.uint8)


def construct_roi(
    prior: np.ndarray,
    energy: np.ndarray,
    target: np.ndarray,
    valid_fraction: np.ndarray,
    native_scale: float,
    safety_px: int = 96,
) -> np.ndarray:
    prior = np.asarray(prior, dtype=np.float32)
    prior_selection = prior > 0.05
    energy_norm = np.clip(energy / robust_scale(energy, prior_selection), 0, 1)
    target_norm = np.clip(target / robust_scale(target, prior_selection), 0, 1)
    prior_norm = np.clip(prior / robust_scale(prior, prior_selection), 0, 1)
    fused = 0.45 * prior_norm + 0.35 * energy_norm + 0.20 * target_norm
    fused *= np.clip(valid_fraction / 0.5, 0.25, 1.0)
    candidate = ((fused > 0.12) & (prior > 0.03)).astype(np.uint8)
    close_radius = max(3, int(round(24 * native_scale)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_radius + 1, 2 * close_radius + 1))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    if count <= 1:
        raise RuntimeError("No connected ROI candidate was found")
    scores = np.asarray([np.sum(prior_norm[labels == label]) for label in range(count)])
    scores[0] = 0
    best = int(np.argmax(scores))
    selected = np.zeros_like(candidate)
    for label in range(1, count):
        if scores[label] >= 0.03 * scores[best] and stats[label, cv2.CC_STAT_AREA] >= 16:
            selected[labels == label] = 1
    selected = fill_holes(selected)
    safety = max(1, int(round(safety_px * native_scale)))
    safety_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * safety + 1, 2 * safety + 1))
    roi = cv2.dilate(selected, safety_kernel)
    return roi.astype(np.uint8)


def make_blend_mask(roi: np.ndarray, feather_px: int = 32) -> np.ndarray:
    roi = np.asarray(roi, dtype=np.uint8)
    if feather_px <= 0:
        return roi.astype(np.float32)
    distance = cv2.distanceTransform((1 - roi).astype(np.uint8), cv2.DIST_L2, 3)
    return np.clip(1.0 - distance / feather_px, 0.0, 1.0).astype(np.float32)


def resize_map(values: np.ndarray, shape: tuple[int, int], interpolation: int = cv2.INTER_CUBIC) -> np.ndarray:
    resized = cv2.resize(values, (shape[1], shape[0]), interpolation=interpolation)
    return np.nan_to_num(resized, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def heat_overlay(image: np.ndarray, values: np.ndarray, maximum: float | None = None) -> np.ndarray:
    maximum = maximum or robust_scale(values, np.isfinite(values), 99)
    normalized = np.clip(values / maximum, 0, 1)
    heat = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return cv2.addWeighted(image, 0.55, heat, 0.45, 0)


def roi_overlay(image: np.ndarray, roi: np.ndarray, rejected: np.ndarray | None = None) -> np.ndarray:
    output = image.copy()
    tint = np.zeros_like(output)
    tint[..., 1] = 255
    output = np.where(roi[..., None].astype(bool), cv2.addWeighted(output, 0.78, tint, 0.22, 0), output)
    if rejected is not None:
        rejected_heat = cv2.applyColorMap(np.clip(rejected, 0, 1).astype(np.uint8), cv2.COLORMAP_HOT)
        outside = (roi == 0) & (rejected > 64)
        output[outside] = cv2.addWeighted(output, 0.45, rejected_heat, 0.55, 0)[outside]
    contours, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, (80, 255, 80), max(2, image.shape[1] // 1000))
    return output


def add_flow_vectors(image: np.ndarray, flow: np.ndarray, scale: float, step: int = 30) -> np.ndarray:
    output = image.copy()
    for y in range(step // 2, flow.shape[0], step):
        for x in range(step // 2, flow.shape[1], step):
            dx, dy = flow[y, x] / scale * 4.0
            if np.hypot(dx, dy) < 1:
                continue
            cv2.arrowedLine(output, (x, y), (int(round(x + dx)), int(round(y + dy))), (0, 255, 255), 1, tipLength=0.25)
    return output


def labelled_panel(image: np.ndarray, label: str, size: tuple[int, int]) -> np.ndarray:
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    panel = np.full((size[1] + 42, size[0], 3), 255, dtype=np.uint8)
    panel[42:] = resized
    cv2.putText(panel, label, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
    return panel


def rectangle_values(values: np.ndarray, shape: tuple[int, int], rectangles: list[list[float]]) -> np.ndarray:
    selection = roi_mask(shape, rectangles, []) > 0
    return values[selection]


def save_camera_preview(
    path: Path,
    raw: np.ndarray,
    prior: np.ndarray,
    energy: np.ndarray,
    target: np.ndarray,
    roi: np.ndarray,
    flow: np.ndarray,
    scale: float,
) -> None:
    height, width = raw.shape[:2]
    small_flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
    flow_image = add_flow_vectors(heat_overlay(raw, energy), small_flow, scale, step=max(20, width // 50))
    rejected = np.clip(energy / robust_scale(energy, roi == 0), 0, 1)
    panels = [
        labelled_panel(roi_overlay(raw, roi), "Final protected ROI (green)", (1280, 720)),
        labelled_panel(flow_image, "Dense flow energy + representative vectors", (1280, 720)),
        labelled_panel(heat_overlay(raw, prior), "Existing bandpass prior", (1280, 720)),
        labelled_panel(roi_overlay(heat_overlay(raw, target), roi, (rejected * 255).astype(np.uint8)), "Target-band heat / rejected flow in red", (1280, 720)),
    ]
    sheet = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def write_roi_video(
    path: Path,
    paths: list[Path],
    roi: np.ndarray,
    energy: np.ndarray,
    stride: int = 3,
) -> int:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (960, 540))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video {path}")
    count = 0
    for frame_path in paths[::stride]:
        raw = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        overlay = roi_overlay(raw, roi)
        heat = heat_overlay(raw, energy)
        heat = cv2.resize(heat, (320, 180), interpolation=cv2.INTER_AREA)
        overlay = cv2.resize(overlay, (960, 540), interpolation=cv2.INTER_AREA)
        overlay[10:190, 630:950] = heat
        cv2.putText(overlay, "ROI / aggregate flow inset", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(overlay)
        count += 1
    writer.release()
    return count


def process_camera(
    scene: Path,
    camera: str,
    offsets: dict,
    output: Path,
    scale: float,
    pair_stride: int,
    safety_px: int,
    feather_px: int,
    frequency: float,
    offband_frequency: float,
    static_rectangles: dict,
) -> dict:
    paths = frame_paths(scene, camera)
    frames = load_normalized_frames(paths, scale)
    times = camera_times(offsets, camera, len(paths))
    prior_path = scene / "motion_masks" / f"{camera}.npy"
    if not prior_path.is_file():
        raise FileNotFoundError(f"Missing temporal prior {prior_path}")
    prior_native = np.load(prior_path).astype(np.float32)
    prior = cv2.resize(prior_native, (frames[0].shape[1], frames[0].shape[0]), interpolation=cv2.INTER_AREA)
    evidence = compute_flow_evidence(
        frames,
        times,
        frequency,
        offband_frequency=offband_frequency,
        pair_stride=pair_stride,
        prior=prior,
    )
    roi_small = construct_roi(
        prior,
        evidence["energy"],
        evidence["target"],
        evidence["valid_fraction"],
        native_scale=scale,
        safety_px=safety_px,
    )
    first = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Could not read {paths[0]}")
    shape = first.shape[:2]
    roi = resize_map(roi_small, shape, interpolation=cv2.INTER_NEAREST)
    roi = (roi > 0.5).astype(np.uint8)
    blend = make_blend_mask(roi, feather_px=feather_px)
    energy = np.clip(resize_map(evidence["energy"], shape), 0, None)
    target = np.clip(resize_map(evidence["target"], shape), 0, None)
    offband = np.clip(resize_map(evidence["offband"], shape), 0, None)
    valid = np.clip(resize_map(evidence["valid_fraction"], shape), 0, 1)
    inside = roi > 0
    outside = ~inside
    static = static_rectangles.get(camera, {}).get("static", [])
    static_values = rectangle_values(target, shape, static) if static else np.asarray([])
    static_energy = float(np.median(static_values)) if static_values.size else None
    roi_energy = float(np.median(target[inside]))
    stats = {
        "frames": len(paths),
        "flow_pairs": evidence["pair_count"],
        "representative_pair_zero_based": evidence["representative_pair"],
        "roi_area_fraction": float(inside.mean()),
        "protected_area_fraction": float((blend >= 1).mean()),
        "mean_blend": float(blend.mean()),
        "mean_valid_flow_fraction": float(valid.mean()),
        "flow_energy_p50": float(np.percentile(energy, 50)),
        "flow_energy_p95": float(np.percentile(energy, 95)),
        "target_p95": float(np.percentile(target, 95)),
        "rejected_flow_energy_fraction": float(energy[outside].sum() / max(energy.sum(), 1e-12)),
        "prior_mass_outside_roi": float(prior_native[outside].sum() / max(prior_native.sum(), 1e-12)),
        "background_offband_over_target_p50": float(np.median(offband[outside] / np.maximum(target[outside], 1e-8))),
        "static_target_over_roi_target": float(static_energy / max(roi_energy, 1e-12)) if static_energy is not None else None,
        "source_frames_sha256": paths_sha256(paths),
    }
    np.save(output / "roi_masks" / f"{camera}.npy", roi)
    np.save(output / "blend_masks" / f"{camera}.npy", blend)
    np.savez_compressed(
        output / "maps" / f"{camera}.npz",
        energy=energy.astype(np.float16),
        target_band=target.astype(np.float16),
        offband=offband.astype(np.float16),
        valid_fraction=valid.astype(np.float16),
        prior=prior_native.astype(np.float16),
        representative_flow=evidence["representative_flow"].astype(np.float16),
        flow_scale=np.asarray(scale),
    )
    save_camera_preview(
        output / "previews" / f"{camera}_roi.jpg",
        first,
        prior_native,
        energy,
        target,
        roi,
        evidence["representative_flow"],
        scale,
    )
    stats["video_frames"] = 0
    if camera == "cam01":
        stats["video_frames"] = write_roi_video(
            output / "previews" / "cam01_roi.mp4", paths, roi, energy
        )
    return stats


def write_contact_sheet(scene: Path, output: Path, cameras: list[str]) -> None:
    rows = []
    for camera in cameras:
        raw = cv2.imread(str(frame_paths(scene, camera)[0]), cv2.IMREAD_COLOR)
        roi = np.load(output / "roi_masks" / f"{camera}.npy")
        overlay = roi_overlay(raw, roi)
        rows.append(labelled_panel(overlay, f"{camera} — proposed protected ROI", (800, 450)))
    while len(rows) % 2:
        rows.append(np.full_like(rows[0], 255))
    sheet = np.vstack([np.hstack(rows[index:index + 2]) for index in range(0, len(rows), 2)])
    cv2.imwrite(str(output / "previews" / "all_cameras_roi.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def save_revision_preview(path: Path, raw: np.ndarray, previous: np.ndarray, refined: np.ndarray) -> None:
    added = (refined > 0) & (previous == 0)
    added_image = raw.copy()
    magenta = np.zeros_like(raw)
    magenta[..., 0] = 255
    magenta[..., 2] = 255
    added_image[added] = cv2.addWeighted(raw, 0.30, magenta, 0.70, 0)[added]
    panels = [
        labelled_panel(roi_overlay(raw, previous), "Before refinement", (960, 540)),
        labelled_panel(roi_overlay(raw, refined), "After — additive hole refinement", (960, 540)),
        labelled_panel(added_image, f"Added coverage: {added.sum():,} px", (960, 540)),
    ]
    sheet = np.hstack(panels)
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])


def refine_existing(
    scene: Path,
    source: Path,
    output: Path,
    cameras: list[str],
    closing_radius_px: int,
    refinement_mode: str,
) -> None:
    if source.resolve() == output.resolve():
        raise ValueError("Refinement output must differ from its source")
    if not (source / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing source manifest in {source}")
    shutil.copytree(source, output, dirs_exist_ok=True)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    revision = {"source": str(source.resolve()), "additive_only": True, "cameras": {}}
    for camera in cameras:
        previous = np.load(output / "roi_masks" / f"{camera}.npy").astype(np.uint8)
        if refinement_mode == "convex-hull":
            refined = convex_hull_roi(previous)
        else:
            refined = refine_roi(previous, closing_radius_px=closing_radius_px)
        added = (refined > 0) & (previous == 0)
        if np.any((previous > 0) & (refined == 0)):
            raise AssertionError(f"Additive refinement removed pixels in {camera}")
        blend = make_blend_mask(refined, feather_px=int(manifest["parameters"]["feather_px"]))
        np.save(output / "roi_masks" / f"{camera}.npy", refined)
        np.save(output / "blend_masks" / f"{camera}.npy", blend)
        raw = cv2.imread(str(frame_paths(scene, camera)[0]), cv2.IMREAD_COLOR)
        with np.load(output / "maps" / f"{camera}.npz") as maps:
            prior = maps["prior"].astype(np.float32)
            energy = maps["energy"].astype(np.float32)
            target = maps["target_band"].astype(np.float32)
            representative_flow = maps["representative_flow"].astype(np.float32)
            flow_scale = float(maps["flow_scale"])
        save_camera_preview(
            output / "previews" / f"{camera}_roi.jpg",
            raw,
            prior,
            energy,
            target,
            refined,
            representative_flow,
            flow_scale,
        )
        save_revision_preview(
            output / "previews" / f"{camera}_hole_refinement.jpg", raw, previous, refined
        )
        outside = refined == 0
        stats = manifest["cameras"][camera]
        stats["roi_area_fraction"] = float((refined > 0).mean())
        stats["protected_area_fraction"] = float((blend >= 1).mean())
        stats["mean_blend"] = float(blend.mean())
        stats["prior_mass_outside_roi"] = float(prior[outside].sum() / max(prior.sum(), 1e-12))
        revision["cameras"][camera] = {
            "added_pixels": int(added.sum()),
            "added_area_fraction": float(added.mean()),
            "removed_pixels": 0,
            "roi_area_fraction_before": float((previous > 0).mean()),
            "roi_area_fraction_after": float((refined > 0).mean()),
        }
        print(f"[ROI refine] {camera}: {json.dumps(revision['cameras'][camera])}", flush=True)
    manifest["generator"] = f"roi-background-{refinement_mode}-refinement"
    manifest["visual_acceptance"] = "PENDING_USER"
    manifest["parameters"]["native_hole_closing_radius_px"] = closing_radius_px
    manifest["parameters"]["refinement_mode"] = refinement_mode
    manifest["parameters"]["refined_cameras"] = cameras
    manifest["refinement"] = revision
    manifest.setdefault("review_notes", []).append(
        f"{', '.join(cameras)} received additive-only {refinement_mode} refinement; all other masks are unchanged."
    )
    write_contact_sheet(scene, output, list(manifest["cameras"]))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cameras", nargs="+", default=[f"cam{index:02d}" for index in range(1, 11)])
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--pair-stride", type=int, default=4)
    parser.add_argument("--safety-px", type=int, default=96)
    parser.add_argument("--feather-px", type=int, default=32)
    parser.add_argument("--frequency", type=float, default=5.690745121784875)
    parser.add_argument("--offband-frequency", type=float, default=2.0)
    parser.add_argument("--refine-from", type=Path, default=None)
    parser.add_argument("--native-close-radius-px", type=int, default=48)
    parser.add_argument("--refinement-mode", choices=["closing", "convex-hull"], default="closing")
    parser.add_argument(
        "--static-rois",
        type=Path,
        default=Path(__file__).parent / "configs" / "real_turbine_rois.json",
    )
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.out}")
    if args.refine_from is not None:
        refine_existing(
            args.scene,
            args.refine_from,
            args.out,
            args.cameras,
            args.native_close_radius_px,
            args.refinement_mode,
        )
        return
    for directory in ("roi_masks", "blend_masks", "maps", "previews"):
        (args.out / directory).mkdir(parents=True, exist_ok=True)
    offsets_path = args.scene / "offsets.json"
    offsets = json.loads(offsets_path.read_text(encoding="utf-8"))
    static_rectangles = json.loads(args.static_rois.read_text(encoding="utf-8"))
    manifest = {
        "generator": GENERATOR_VERSION,
        "visual_acceptance": "PENDING_USER",
        "scene": str(args.scene.resolve()),
        "offsets_sha256": file_sha256(offsets_path),
        "parameters": {
            "scale": args.scale,
            "pair_stride": args.pair_stride,
            "pair_steps": [1, 2],
            "safety_px": args.safety_px,
            "feather_px": args.feather_px,
            "frequency_hz": args.frequency,
            "offband_frequency_hz": args.offband_frequency,
            "flow": "Farneback forward/backward, median-luminance normalized",
        },
        "cameras": {},
    }
    for camera in args.cameras:
        print(f"[ROI] {camera}", flush=True)
        manifest["cameras"][camera] = process_camera(
            args.scene,
            camera,
            offsets,
            args.out,
            args.scale,
            args.pair_stride,
            args.safety_px,
            args.feather_px,
            args.frequency,
            args.offband_frequency,
            static_rectangles,
        )
        print(json.dumps(manifest["cameras"][camera], indent=2), flush=True)
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_contact_sheet(args.scene, args.out, args.cameras)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
