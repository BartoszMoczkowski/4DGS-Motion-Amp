"""Fixed image transforms for motion/segmentation filter comparisons."""

from __future__ import annotations

import cv2
import numpy as np

FILTER_NAMES = ("raw", "gaussian1", "gaussian2", "median5", "bilateral", "dog", "clahe", "gradient")


def apply_image_filter(image: np.ndarray, name: str) -> np.ndarray:
    if name == "raw":
        return image
    if name == "gaussian1":
        return cv2.GaussianBlur(image, (0, 0), 1.0)
    if name == "gaussian2":
        return cv2.GaussianBlur(image, (0, 0), 2.0)
    if name == "median5":
        return cv2.medianBlur(image, 5)
    if name == "bilateral":
        return cv2.bilateralFilter(image, 9, 25.0, 5.0)
    if name == "dog":
        low = cv2.GaussianBlur(image, (0, 0), 1.0).astype(np.float32)
        high = cv2.GaussianBlur(image, (0, 0), 2.0).astype(np.float32)
        return np.clip((low - high) * 2.0 + 128.0, 0.0, 255.0).astype(np.uint8)
    if name == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
    if name == "gradient":
        dx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
        return np.clip(cv2.magnitude(dx, dy) * 0.5, 0.0, 255.0).astype(np.uint8)
    raise ValueError(f"Unknown image filter: {name}")
