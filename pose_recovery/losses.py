"""Silhouette distance-transform and ROI-masked photometric losses for 6-DoF pose refinement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt


def precompute_distance_transform(mask: torch.Tensor) -> torch.Tensor:
    """Compute normalized 2D Euclidean distance transform outside foreground ``mask`` ``(1, H, W)``.

    Pixels inside the target silhouette have distance ``0``; pixels outside have
    distance ``EDT(1 - mask) / hypot(H, W)`` in ``[0, 1]``.
    """
    m = (mask.detach().cpu().squeeze(0).numpy() > 0.5)
    h, w = m.shape
    diag = math.hypot(h, w)
    if not m.any():
        return torch.zeros((1, h, w), dtype=torch.float32, device=mask.device)
    dt = distance_transform_edt(~m).astype(np.float32) / float(diag)
    return torch.from_numpy(dt).unsqueeze(0).to(mask.device)


def _soft_centroid(mask: torch.Tensor) -> torch.Tensor:
    """Differentiable normalized 2D centroid ``(cx, cy)`` in ``[0, 1]^2`` of ``mask`` ``(1, H, W)``."""
    _, h, w = mask.shape
    ys = torch.linspace(0.0, 1.0, h, device=mask.device, dtype=mask.dtype).view(1, h, 1)
    xs = torch.linspace(0.0, 1.0, w, device=mask.device, dtype=mask.dtype).view(1, 1, w)
    mass = mask.sum() + 1e-6
    cx = (mask * xs).sum() / mass
    cy = (mask * ys).sum() / mass
    return torch.stack([cx, cy], dim=0)


def silhouette_distance_loss(
    pred_mask: torch.Tensor,
    gt_mask: torch.Tensor,
    dt_out: torch.Tensor,
    w_overlap: float = 1.0,
    w_dt: float = 4.0,
    w_centroid: float = 1.0,
) -> torch.Tensor:
    """Combined silhouette loss with non-zero gradients even at zero overlap.

    - ``overlap``: L1 difference ``|pred - gt|``
    - ``dt_pull``: distance-transform penalty ``sum(pred * dt_out) / (sum(pred) + eps)``
      pulling rendered silhouette mass directly toward the target silhouette
    - ``centroid``: L2 distance between predicted and target soft centroids
    """
    loss = torch.zeros((), dtype=pred_mask.dtype, device=pred_mask.device)
    if w_overlap > 0.0:
        loss = loss + w_overlap * (pred_mask - gt_mask).abs().mean()
    if w_dt > 0.0:
        dt_pull = (pred_mask * dt_out).sum() / (pred_mask.sum() + 1e-4)
        loss = loss + w_dt * dt_pull
    if w_centroid > 0.0 and gt_mask.sum().item() > 1.0:
        c_pred = _soft_centroid(pred_mask)
        c_gt = _soft_centroid(gt_mask)
        loss = loss + w_centroid * torch.linalg.norm(c_pred - c_gt)
    return loss


def dilate_mask(mask: torch.Tensor, radius: int = 4) -> torch.Tensor:
    """Fast GPU morphological dilation of a ``(1, H, W)`` mask via max-pooling."""
    if radius <= 0:
        return mask
    k = 2 * radius + 1
    return F.max_pool2d(mask.unsqueeze(0), kernel_size=k, stride=1, padding=radius).squeeze(0)


def photometric_loss(
    pred_rgb: torch.Tensor,
    gt_rgb: torch.Tensor,
    roi_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """L1 photometric loss, optionally restricted to ``roi_mask`` ``(1, H, W)``."""
    diff = (pred_rgb - gt_rgb).abs().mean(dim=0, keepdim=True)  # (1, H, W)
    if roi_mask is not None:
        w = roi_mask.detach()
        denom = w.sum()
        if denom.item() > 1.0:
            return (diff * w).sum() / denom
    return diff.mean()


@dataclass
class LossWeights:
    w_mask_overlap: float = 1.0
    w_mask_dt: float = 4.0
    w_mask_centroid: float = 0.5
    w_rgb: float = 1.0
    rgb_roi_dilate: int = 6
