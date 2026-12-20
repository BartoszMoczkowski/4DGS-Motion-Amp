"""Lens undistortion utilities (SIMPLE_RADIAL / OPENCV -> ideal PINHOLE)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .io_utils import read_cameras_binary


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    model: str
    K: np.ndarray          # 3x3 float64
    dist: np.ndarray       # 5-elem float64 [k1, k2, p1, p2, k3]

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "model": self.model,
            "K": self.K.tolist(),
            "dist": self.dist.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CameraIntrinsics":
        return cls(
            width=int(d["width"]),
            height=int(d["height"]),
            model=str(d["model"]),
            K=np.array(d["K"], dtype=np.float64),
            dist=np.array(d["dist"], dtype=np.float64),
        )


@dataclass
class UndistortPlan:
    src_intrinsics: CameraIntrinsics
    new_K: np.ndarray       # 3x3 float64 PINHOLE intrinsics
    out_width: int
    out_height: int
    roi: tuple[int, int, int, int]  # (x, y, w, h)
    map_x: np.ndarray       # float32 (out_H, out_W)
    map_y: np.ndarray       # float32 (out_H, out_W)
    _grid_x: np.ndarray | None = None
    _grid_y: np.ndarray | None = None

    def remap(self, img: np.ndarray, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        return cv2.remap(img, self.map_x, self.map_y, interpolation, borderMode=cv2.BORDER_CONSTANT)

    def make_scaled_maps(self, target_w: int, target_h: int) -> tuple[np.ndarray, np.ndarray]:
        """Return downscaled (map_x, map_y) that remap full-res distorted img directly to (target_w, target_h)."""
        mx = cv2.resize(self.map_x, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        my = cv2.resize(self.map_y, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return mx, my

    def remap_with_homography(
        self,
        img: np.ndarray,
        H_src_to_dst: np.ndarray,
        interpolation: int = cv2.INTER_LINEAR,
        border_value: tuple[int, int, int] = (0, 0, 0),
    ) -> np.ndarray:
        """Single-pass fused undistortion + homography stabilization warp.

        H_src_to_dst maps undistorted frame_t coordinates -> undistorted ref coordinates.
        Fast-paths to plain undistortion when H is within 0.05 px of identity at all corners.
        """
        H = np.asarray(H_src_to_dst, dtype=np.float64)
        h, w = self.out_height, self.out_width
        corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], dtype=np.float64).T
        warped_c = H @ corners
        warped_c = warped_c[:2] / warped_c[2:3]
        if float(np.max(np.abs(warped_c - corners[:2]))) < 0.05:
            return self.remap(img, interpolation=interpolation)

        if self._grid_x is None or self._grid_y is None:
            self._grid_x, self._grid_y = np.meshgrid(
                np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
            )
        H_inv = np.linalg.inv(H)
        xs, ys = self._grid_x, self._grid_y
        denom = (H_inv[2, 0] * xs + H_inv[2, 1] * ys + H_inv[2, 2]).astype(np.float32)
        ux = ((H_inv[0, 0] * xs + H_inv[0, 1] * ys + H_inv[0, 2]) / denom).astype(np.float32)
        uy = ((H_inv[1, 0] * xs + H_inv[1, 1] * ys + H_inv[1, 2]) / denom).astype(np.float32)
        comp_x = cv2.remap(self.map_x, ux, uy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)
        comp_y = cv2.remap(self.map_y, ux, uy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)
        return cv2.remap(
            img,
            comp_x,
            comp_y,
            interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_value,
        )

    def pinhole_params(self, scale: float = 1.0) -> dict[str, Any]:
        w = int(round(self.out_width * scale))
        h = int(round(self.out_height * scale))
        fx = float(self.new_K[0, 0] * scale)
        fy = float(self.new_K[1, 1] * scale)
        cx = float(self.new_K[0, 2] * scale)
        cy = float(self.new_K[1, 2] * scale)
        return {"model": "PINHOLE", "width": w, "height": h, "params": [fx, fy, cx, cy]}


def intrinsics_from_simple_radial(width: int, height: int, params: list[float]) -> CameraIntrinsics:
    f, cx, cy, k1 = [float(v) for v in params[:4]]
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return CameraIntrinsics(width=width, height=height, model="SIMPLE_RADIAL", K=K, dist=dist)


def intrinsics_from_colmap_cameras_bin(cameras_bin: str | Path) -> CameraIntrinsics:
    cams = read_cameras_binary(cameras_bin)
    cam = cams[min(cams.keys())]
    model = cam["model"]
    w, h = cam["width"], cam["height"]
    p = cam["params"]
    if model == "SIMPLE_RADIAL":
        return intrinsics_from_simple_radial(w, h, list(p))
    if model == "PINHOLE":
        K = np.array([[p[0], 0.0, p[2]], [0.0, p[1], p[3]], [0.0, 0.0, 1.0]], dtype=np.float64)
        return CameraIntrinsics(w, h, model, K, np.zeros(5, dtype=np.float64))
    if model == "RADIAL":
        K = np.array([[p[0], 0.0, p[1]], [0.0, p[0], p[2]], [0.0, 0.0, 1.0]], dtype=np.float64)
        return CameraIntrinsics(w, h, model, K, np.array([p[3], p[4], 0.0, 0.0, 0.0], dtype=np.float64))
    if model == "OPENCV":
        K = np.array([[p[0], 0.0, p[2]], [0.0, p[1], p[3]], [0.0, 0.0, 1.0]], dtype=np.float64)
        return CameraIntrinsics(w, h, model, K, np.array([p[4], p[5], p[6], p[7], 0.0], dtype=np.float64))
    raise ValueError(f"Unsupported COLMAP camera model for undistortion: {model}")


def build_undistort_plan(intr: CameraIntrinsics, alpha: float = 0.0) -> UndistortPlan:
    """Build an undistortion map producing an ideal PINHOLE camera.

    When alpha == 0.0, OpenCV crops out black border pixels; we keep the output
    dimensions equal to (width, height) by using the optimal new camera matrix
    at the same canvas size (no black corners, exact centered PINHOLE K).
    """
    w, h = intr.width, intr.height
    if np.allclose(intr.dist, 0.0, atol=1e-9):
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return UndistortPlan(
            src_intrinsics=intr,
            new_K=intr.K.copy(),
            out_width=w,
            out_height=h,
            roi=(0, 0, w, h),
            map_x=xs,
            map_y=ys,
        )

    new_K, roi = cv2.getOptimalNewCameraMatrix(intr.K, intr.dist, (w, h), alpha=float(alpha), newImgSize=(w, h))
    map_x, map_y = cv2.initUndistortRectifyMap(intr.K, intr.dist, None, new_K, (w, h), cv2.CV_32FC1)
    return UndistortPlan(
        src_intrinsics=intr,
        new_K=new_K,
        out_width=w,
        out_height=h,
        roi=(int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])),
        map_x=map_x,
        map_y=map_y,
    )


def save_intrinsics_json(intr: CameraIntrinsics, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(intr.to_dict(), f, indent=2)


def load_intrinsics_json(path: str | Path) -> CameraIntrinsics:
    with open(path, "r", encoding="utf-8") as f:
        return CameraIntrinsics.from_dict(json.load(f))
