"""Coarse-to-fine multi-view 6-DoF pose optimizer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch

from .cameras import CameraView
from .gaussian_object import FrozenBackground, FrozenGaussianObject
from .losses import (
    LossWeights,
    dilate_mask,
    photometric_loss,
    precompute_distance_transform,
    silhouette_distance_loss,
)
from .renderer import render_pose_rgb, render_pose_silhouette
from .se3 import PoseSE3


@dataclass
class StageConfig:
    name: str
    scale: float
    iters: int
    lr_t: float
    lr_r: float
    weights: LossWeights
    early_stop_tol: float = 1e-5


@dataclass
class RefinementConfig:
    stages: List[StageConfig] = field(
        default_factory=lambda: [
            StageConfig(
                name="coarse_1_8",
                scale=0.125,
                iters=45,
                lr_t=0.025,
                lr_r=0.06,
                weights=LossWeights(w_mask_overlap=1.0, w_mask_dt=6.0, w_mask_centroid=1.0, w_rgb=0.25, rgb_roi_dilate=4),
            ),
            StageConfig(
                name="mid_1_4",
                scale=0.25,
                iters=45,
                lr_t=0.008,
                lr_r=0.02,
                weights=LossWeights(w_mask_overlap=1.0, w_mask_dt=3.0, w_mask_centroid=0.25, w_rgb=1.0, rgb_roi_dilate=6),
            ),
            StageConfig(
                name="fine_1_2",
                scale=0.5,
                iters=30,
                lr_t=0.002,
                lr_r=0.005,
                weights=LossWeights(w_mask_overlap=0.5, w_mask_dt=1.0, w_mask_centroid=0.0, w_rgb=2.0, rgb_roi_dilate=8),
            ),
        ]
    )
    occlusion_aware_silhouette: bool = True


@dataclass
class RefinementResult:
    pose: PoseSE3
    loss_history: List[float]
    mask_loss_history: List[float]
    rgb_loss_history: List[float]
    stage_boundaries: List[int]
    total_iters: int
    elapsed_s: float


def refine_pose(
    fg_obj: FrozenGaussianObject,
    cameras: Sequence[CameraView],
    target_provider: Callable[[float], tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]],
    init_pose: Optional[PoseSE3] = None,
    config: Optional[RefinementConfig] = None,
    bg_obj: Optional[FrozenBackground] = None,
) -> RefinementResult:
    """Run coarse-to-fine multi-view 6-DoF pose refinement.

    ``target_provider(scale)`` returns ``(target_rgbs, target_masks)`` dicts
    keyed by ``cam.cam_name`` at the requested resolution scale.
    """
    cfg = config or RefinementConfig()
    pose = (
        PoseSE3(pivot=fg_obj.centroid, device=fg_obj.device)
        if init_pose is None
        else init_pose.clone_detached()
    )

    loss_hist: List[float] = []
    mask_hist: List[float] = []
    rgb_hist: List[float] = []
    stage_boundaries: List[int] = []

    if fg_obj.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for stage in cfg.stages:
        stage_boundaries.append(len(loss_hist))
        target_rgbs, target_masks = target_provider(stage.scale)
        dt_outs = {
            cam.cam_name: precompute_distance_transform(target_masks[cam.cam_name])
            for cam in cameras
        }

        optimizer = torch.optim.Adam(
            [
                {"params": [pose.t], "lr": stage.lr_t},
                {"params": [pose.omega], "lr": stage.lr_r},
            ]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, stage.iters), eta_min=0.1 * min(stage.lr_t, stage.lr_r)
        )

        w = stage.weights
        use_mask = (w.w_mask_overlap > 0.0) or (w.w_mask_dt > 0.0) or (w.w_mask_centroid > 0.0)
        use_rgb = w.w_rgb > 0.0

        prev_loss = None
        for _it in range(stage.iters):
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), dtype=torch.float32, device=fg_obj.device)
            total_mask_val = 0.0
            total_rgb_val = 0.0

            for cam in cameras:
                gt_mask = target_masks[cam.cam_name]
                gt_rgb = target_rgbs[cam.cam_name]
                pred_mask = None

                if use_mask or (use_rgb and w.rgb_roi_dilate > 0):
                    pred_mask = render_pose_silhouette(
                        cam=cam,
                        fg_obj=fg_obj,
                        pose=pose,
                        bg_obj=bg_obj,
                        scale=stage.scale,
                        occlusion_aware=cfg.occlusion_aware_silhouette,
                    )

                if use_mask and pred_mask is not None:
                    m_loss = silhouette_distance_loss(
                        pred_mask=pred_mask,
                        gt_mask=gt_mask,
                        dt_out=dt_outs[cam.cam_name],
                        w_overlap=w.w_mask_overlap,
                        w_dt=w.w_mask_dt,
                        w_centroid=w.w_mask_centroid,
                    )
                    total_loss = total_loss + m_loss
                    total_mask_val += float(m_loss.item())

                if use_rgb:
                    pred_rgb = render_pose_rgb(
                        cam=cam,
                        fg_obj=fg_obj,
                        pose=pose,
                        bg_obj=bg_obj,
                        scale=stage.scale,
                    )
                    if w.rgb_roi_dilate > 0 and pred_mask is not None:
                        union = torch.clamp(pred_mask.detach() + gt_mask, 0.0, 1.0)
                        roi = dilate_mask((union > 0.05).float(), radius=w.rgb_roi_dilate)
                    else:
                        roi = None
                    r_loss = w.w_rgb * photometric_loss(pred_rgb, gt_rgb, roi_mask=roi)
                    total_loss = total_loss + r_loss
                    total_rgb_val += float(r_loss.item())

            inv_n = 1.0 / max(1, len(cameras))
            total_loss = total_loss * inv_n
            total_loss.backward()
            optimizer.step()
            scheduler.step()

            cur_val = float(total_loss.item())
            loss_hist.append(cur_val)
            mask_hist.append(total_mask_val * inv_n)
            rgb_hist.append(total_rgb_val * inv_n)

            if prev_loss is not None and abs(prev_loss - cur_val) < stage.early_stop_tol and _it >= 10:
                break
            prev_loss = cur_val

    if fg_obj.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    return RefinementResult(
        pose=pose.clone_detached(),
        loss_history=loss_hist,
        mask_loss_history=mask_hist,
        rgb_loss_history=rgb_hist,
        stage_boundaries=stage_boundaries,
        total_iters=len(loss_hist),
        elapsed_s=elapsed_s,
    )
