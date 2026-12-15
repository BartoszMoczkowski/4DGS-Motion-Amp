"""Differentiable multi-resolution RGB and foreground-silhouette rasterizer."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from .cameras import CameraView
from .gaussian_object import FrozenBackground, FrozenGaussianObject
from .se3 import PoseSE3


def _make_rasterizer(cam: CameraView, scale: float, bg_color: torch.Tensor, sh_degree: int = 0):
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    h, w = cam.scaled_hw(scale)
    tanfovx = math.tan(cam.FoVx * 0.5)
    tanfovy = math.tan(cam.FoVy * 0.5)
    settings = GaussianRasterizationSettings(
        image_height=h,
        image_width=w,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=cam.world_view_transform,
        projmatrix=cam.full_proj_transform,
        sh_degree=sh_degree,
        campos=cam.camera_center,
        prefiltered=False,
        debug=False,
    )
    return GaussianRasterizer(raster_settings=settings)


def render_pose_rgb(
    cam: CameraView,
    fg_obj: FrozenGaussianObject,
    pose: PoseSE3,
    bg_obj: Optional[FrozenBackground] = None,
    scale: float = 1.0,
    bg_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """Render differentiable ``(3, H, W)`` RGB image of the transformed FG (optionally over frozen BG)."""
    dev = fg_obj.device
    bg_tensor = torch.tensor(bg_color, dtype=torch.float32, device=dev)
    rasterizer = _make_rasterizer(cam, scale=scale, bg_color=bg_tensor, sh_degree=0)

    R = pose.R()
    means_fg = pose.transform_points(fg_obj.xyz)
    rots_fg = pose.transform_rotations(fg_obj.rotations)
    colors_fg = fg_obj.eval_rotated_colors(means_fg, R, cam.camera_center)

    if bg_obj is not None:
        colors_bg = bg_obj.get_precomp_colors(cam.cam_name, cam.camera_center)
        means = torch.cat([bg_obj.xyz, means_fg], dim=0)
        scales = torch.cat([bg_obj.scales, fg_obj.scales], dim=0)
        rots = torch.cat([bg_obj.rotations, rots_fg], dim=0)
        opacities = torch.cat([bg_obj.opacities, fg_obj.opacities], dim=0)
        colors = torch.cat([colors_bg, colors_fg], dim=0)
    else:
        means = means_fg
        scales = fg_obj.scales
        rots = rots_fg
        opacities = fg_obj.opacities
        colors = colors_fg

    means2D = torch.zeros_like(means, dtype=means.dtype, device=dev)
    rendered_image, _radii, _depth = rasterizer(
        means3D=means,
        means2D=means2D,
        shs=None,
        colors_precomp=colors,
        opacities=opacities,
        scales=scales,
        rotations=rots,
        cov3D_precomp=None,
    )
    return rendered_image


def render_pose_silhouette(
    cam: CameraView,
    fg_obj: FrozenGaussianObject,
    pose: PoseSE3,
    bg_obj: Optional[FrozenBackground] = None,
    scale: float = 1.0,
    occlusion_aware: bool = True,
) -> torch.Tensor:
    """Render differentiable ``(1, H, W)`` foreground alpha silhouette in ``[0, 1]``.

    Sets foreground precomputed colors to ``1`` and (when ``occlusion_aware`` is
    True and ``bg_obj`` is provided) background colors to ``0`` on a black canvas,
    yielding the exact differentiable occlusion-aware foreground alpha mask.
    """
    dev = fg_obj.device
    bg_tensor = torch.zeros(3, dtype=torch.float32, device=dev)
    rasterizer = _make_rasterizer(cam, scale=scale, bg_color=bg_tensor, sh_degree=0)

    means_fg = pose.transform_points(fg_obj.xyz)
    rots_fg = pose.transform_rotations(fg_obj.rotations)
    colors_fg = torch.ones((fg_obj.num_points, 3), dtype=torch.float32, device=dev)

    if occlusion_aware and bg_obj is not None:
        colors_bg = torch.zeros((bg_obj.num_points, 3), dtype=torch.float32, device=dev)
        means = torch.cat([bg_obj.xyz, means_fg], dim=0)
        scales = torch.cat([bg_obj.scales, fg_obj.scales], dim=0)
        rots = torch.cat([bg_obj.rotations, rots_fg], dim=0)
        opacities = torch.cat([bg_obj.opacities, fg_obj.opacities], dim=0)
        colors = torch.cat([colors_bg, colors_fg], dim=0)
    else:
        means = means_fg
        scales = fg_obj.scales
        rots = rots_fg
        opacities = fg_obj.opacities
        colors = colors_fg

    means2D = torch.zeros_like(means, dtype=means.dtype, device=dev)
    rendered_image, _radii, _depth = rasterizer(
        means3D=means,
        means2D=means2D,
        shs=None,
        colors_precomp=colors,
        opacities=opacities,
        scales=scales,
        rotations=rots,
        cov3D_precomp=None,
    )
    return rendered_image[0:1].clamp(0.0, 1.0)


def render_static_bg_rgb(
    cam: CameraView,
    bg_obj: FrozenBackground,
    scale: float = 1.0,
) -> torch.Tensor:
    """Render static background only ``(3, H, W)`` (used for automatic BG subtraction masks)."""
    dev = bg_obj.device
    bg_tensor = torch.zeros(3, dtype=torch.float32, device=dev)
    rasterizer = _make_rasterizer(cam, scale=scale, bg_color=bg_tensor, sh_degree=0)
    colors_bg = bg_obj.get_precomp_colors(cam.cam_name, cam.camera_center)
    means2D = torch.zeros_like(bg_obj.xyz, dtype=bg_obj.xyz.dtype, device=dev)
    with torch.no_grad():
        rendered_image, _radii, _depth = rasterizer(
            means3D=bg_obj.xyz,
            means2D=means2D,
            shs=None,
            colors_precomp=colors_bg,
            opacities=bg_obj.opacities,
            scales=bg_obj.scales,
            rotations=bg_obj.rotations,
            cov3D_precomp=None,
        )
    return rendered_image
