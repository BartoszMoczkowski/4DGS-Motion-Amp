"""Standalone 6-DoF rigid pose recovery for frozen segmented 3D Gaussian objects.

This package is intentionally decoupled from the main 4DGS orchestrator and
training pipeline. It reuses ``diff_gaussian_rasterization`` directly for
differentiable RGB and foreground silhouette rendering.
"""

from .se3 import PoseSE3, pose_error, quat_mul_wxyz, rotmat_to_quat_wxyz, so3_exp, so3_exp_quat_wxyz

__all__ = [
    "PoseSE3",
    "pose_error",
    "quat_mul_wxyz",
    "rotmat_to_quat_wxyz",
    "so3_exp",
    "so3_exp_quat_wxyz",
]
