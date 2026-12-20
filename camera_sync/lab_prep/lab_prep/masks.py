"""Automatic static-background mask estimation from temporal variance (MAD)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .config import StaticMaskConfig


def estimate_static_mask_from_frames(
    gray_frames: list[np.ndarray],
    mad_threshold: float = 6.0,
    dilate_px: int = 35,
    full_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Compute a uint8 binary mask (255 = static background, 0 = dynamic foreground).

    Parameters
    ----------
    gray_frames:
        List of 2D uint8 grayscale images (all same shape, typically downscaled).
    mad_threshold:
        Temporal MAD threshold in gray levels (0..255). Pixels exceeding this
        are flagged as dynamic (e.g. spinning turbine blades).
    dilate_px:
        Dilation radius in *full-res* pixels around dynamic regions.
    full_shape:
        Optional (H, W) to upsample the returned mask to.
    """
    if len(gray_frames) < 3:
        h, w = full_shape if full_shape is not None else gray_frames[0].shape[:2]
        return np.full((h, w), 255, dtype=np.uint8)

    stack = np.stack(gray_frames, axis=0).astype(np.float32)
    # Remove per-frame global brightness offset so exposure flicker does not
    # masquerade as foreground motion.
    frame_medians = np.median(stack, axis=(1, 2), keepdims=True)
    global_med = float(np.median(frame_medians))
    stack_norm = stack - (frame_medians - global_med)

    pixel_med = np.median(stack_norm, axis=0)
    # Use 90th-percentile absolute deviation rather than 50th-percentile MAD:
    # thin spinning blades sweep over a pixel for <50% of frames, so MAD=0 there,
    # whereas p90 reliably flags the full swept rotor disk while resisting single-frame glitches.
    dev_p90 = np.percentile(np.abs(stack_norm - pixel_med[None, ...]), 90, axis=0)

    dynamic = (dev_p90 > float(mad_threshold)).astype(np.uint8) * 255

    # Clean tiny isolated noise, then dilate dynamic region generously
    h_w, w_w = dynamic.shape[:2]
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dynamic = cv2.morphologyEx(dynamic, cv2.MORPH_OPEN, open_k)

    scale_x = (w_w / full_shape[1]) if full_shape is not None else 1.0
    dil_r = max(1, int(round(dilate_px * scale_x)))
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
    dynamic = cv2.dilate(dynamic, dil_k)

    static_mask = (dynamic == 0).astype(np.uint8) * 255

    # Guardrail: if >85% got marked dynamic (e.g. massive camera pan before
    # stabilization), fall back to keeping everything so downstream doesn't starve.
    if float((static_mask > 0).mean()) < 0.15:
        static_mask[:] = 255

    if full_shape is not None and (h_w, w_w) != full_shape:
        static_mask = cv2.resize(static_mask, (full_shape[1], full_shape[0]), interpolation=cv2.INTER_NEAREST)
        static_mask = (static_mask > 127).astype(np.uint8) * 255

    return static_mask


def estimate_camera_static_mask(
    frame_paths: list[Path],
    cfg: StaticMaskConfig,
    preprocess_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Sample frames uniformly for one camera and return a full-res static mask."""
    n = len(frame_paths)
    if n == 0:
        raise ValueError("Empty frame_paths")
    k = min(n, max(3, cfg.sample_frames))
    indices = np.linspace(0, n - 1, k, dtype=int)

    grays: list[np.ndarray] = []
    full_shape: tuple[int, int] | None = None
    for idx in indices:
        im = cv2.imread(str(frame_paths[int(idx)]))
        if im is None:
            continue
        if preprocess_fn is not None:
            im = preprocess_fn(im)
        if full_shape is None:
            full_shape = im.shape[:2]
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if cfg.work_width and gray.shape[1] > cfg.work_width:
            new_h = int(round(gray.shape[0] * cfg.work_width / gray.shape[1]))
            gray = cv2.resize(gray, (cfg.work_width, new_h), interpolation=cv2.INTER_AREA)
        grays.append(gray)

    if not grays or full_shape is None:
        raise RuntimeError("Could not read any frames to estimate static mask")

    return estimate_static_mask_from_frames(
        grays,
        mad_threshold=cfg.mad_threshold,
        dilate_px=cfg.dilate_px,
        full_shape=full_shape,
    )
