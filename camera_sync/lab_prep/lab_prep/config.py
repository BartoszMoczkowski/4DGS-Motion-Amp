"""Configuration schema for lab_prep (pure stdlib + PyYAML, no heavy imports)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class DebandConfig:
    enabled: bool = True
    sample_frames: int = 80
    work_width: int = 480
    work_height: int = 360
    # Number of periodic phase harmonics per pixel (6 captures asymmetric 5-10x PWM duty cycles + 5th/6th harmonics)
    num_harmonics: int = 6
    # Search range for spatial banding frequency (cycles per frame height)
    min_cycles_per_frame: float = 2.0
    max_cycles_per_frame: float = 4.5
    ridge_reg: float = 0.05


@dataclass
class UndistortConfig:
    enabled: bool = True
    # "colmap_auto" | "file" | "dahua_default"
    intrinsics_source: str = "colmap_auto"
    intrinsics_file: Optional[str] = None
    camera_model: str = "SIMPLE_RADIAL"
    # Default Dahua 3200x1800 prior: [f, cx, cy, k1]
    prior_params: list[float] = field(default_factory=lambda: [1846.1, 1600.0, 900.0, -0.238])
    # 0.0 crops all black corners; 1.0 retains all pixels (with black borders)
    alpha: float = 0.0


@dataclass
class StaticMaskConfig:
    sample_frames: int = 40
    # Pixels whose temporal MAD exceeds this (in 0..255 gray) are marked dynamic
    mad_threshold: float = 6.0
    # Morphological dilation radius in pixels (at full-res) around dynamic regions
    dilate_px: int = 35
    # Downscale width used to compute the temporal MAD mask quickly
    work_width: int = 800


@dataclass
class StabilizeConfig:
    enabled: bool = True
    # "affine" (fast, sub-pixel rigid similarity at 1600px) | "homography" | "homography_ecc"
    method: str = "affine"
    ref_frame_idx: int = 1
    # Work width for feature matching / ECC (scaled back to full-res)
    work_width: int = 1600
    ecc_work_width: int = 800
    ecc_iterations: int = 40
    ecc_eps: float = 1e-4
    # Shifts <= max_shift_px are handled by stabilize_and_mask.
    # Shifts > max_shift_px trigger large_drift_policy.
    max_shift_px: float = 15.0
    # "trim_stable_window" | "stabilize_and_mask" | "drop_camera"
    large_drift_policy: str = "trim_stable_window"
    # Minimum contiguous frames required when trimming a stable window
    min_stable_frames: int = 60


@dataclass
class DeflickerConfig:
    enabled: bool = True
    clip_low: int = 4
    clip_high: int = 215
    gamma: float = 2.2
    # Work width for fast static-region luminance/color regression
    work_width: int = 800
    # Odd window size for median/Savitzky-Golay smoothing of gain/bias (0 = disabled)
    smooth_window: int = 9
    max_gain: float = 1.6
    min_gain: float = 0.6


@dataclass
class ColorMatchConfig:
    enabled: bool = True
    # "idt_3dlut" | "mkl_tone" | "correspondence_gain_bias" | "lab_reinhard"
    method: str = "idt_3dlut"
    # "neutral_cams" | "neutral_wb_midpoint" | "cam08" (or any camXX)
    target: str = "neutral_cams"
    # Cameras with known neutral white balance (used as exact target look)
    neutral_cams: list[str] = field(default_factory=lambda: ["cam08", "cam09", "cam10"])
    lut_size: int = 33
    strength: float = 1.0
    chroma_denoise: bool = False
    gamma: float = 2.2
    # L2 regularization pulling gain -> 1, bias -> 0 (correspondence_gain_bias only)
    reg_strength: float = 1e-3
    # Clamp per-channel linear gain to prevent shadow-noise blowup
    max_gain: float = 3.5
    min_gain: float = 0.25
    # Clipping bounds (in 0..255) for correspondence patch sampling
    clip_low: int = 12
    clip_high: int = 242
    patch_radius: int = 4
    # Minimum cross-camera correspondences before falling back to lab_reinhard
    min_correspondences: int = 30
    # Optional path to reuse a precomputed color_calibration.json or luts dir
    calibration_file: Optional[str] = None


@dataclass
class ExportConfig:
    output_root: str = r"Q:\6_12_lab_data_clean"
    scale: float = 1.0
    jpeg_quality: int = 95
    workers: int = 8
    compute_offsets: bool = True
    reuse_rig_if_shift_lt_px: float = 1.0
    colmap_bat: Optional[str] = None
    # Optional baseline prepared scene dir to borrow/re-register COLMAP rig from
    colmap_source_dir: Optional[str] = None


@dataclass
class LabPrepConfig:
    deband: DebandConfig = field(default_factory=DebandConfig)
    undistort: UndistortConfig = field(default_factory=UndistortConfig)
    static_mask: StaticMaskConfig = field(default_factory=StaticMaskConfig)
    stabilize: StabilizeConfig = field(default_factory=StabilizeConfig)
    deflicker: DeflickerConfig = field(default_factory=DeflickerConfig)
    color_match: ColorMatchConfig = field(default_factory=ColorMatchConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LabPrepConfig":
        cfg = cls()
        section_map = {
            "deband": (cfg.deband, DebandConfig),
            "undistort": (cfg.undistort, UndistortConfig),
            "static_mask": (cfg.static_mask, StaticMaskConfig),
            "stabilize": (cfg.stabilize, StabilizeConfig),
            "deflicker": (cfg.deflicker, DeflickerConfig),
            "color_match": (cfg.color_match, ColorMatchConfig),
            "export": (cfg.export, ExportConfig),
        }
        for key, (default_obj, subcls) in section_map.items():
            raw = data.get(key)
            if isinstance(raw, dict):
                merged = asdict(default_obj)
                merged.update(raw)
                setattr(cfg, key, subcls(**merged))
        return cfg

    @classmethod
    def load_yaml(cls, path: str | Path) -> "LabPrepConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)
