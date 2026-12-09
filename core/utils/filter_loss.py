"""Differentiable image-space filter losses (DoG, Sobel, filterbank) for 4DGS training.

Mirrors the exact luminance, separable Gaussian (sigma=1.0, 2.0), and signed Sobel-x/y
operators from ``hex_deform_eval/filtered_loss.py`` with target-detached per-channel RMS
normalization so ``lambda_filter`` has a consistent scale across filter arms.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

VALID_FILTER_ARMS = ("dog", "sobel", "gradient", "filterbank", "gaussian1", "gaussian2")

# Cache small filter kernels per (device, dtype) to avoid per-step allocation overhead.
_KERNEL_CACHE: dict[tuple[str, torch.device, torch.dtype], torch.Tensor] = {}


def _grayscale(image: torch.Tensor) -> torch.Tensor:
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if image.dim() != 4 or image.shape[1] < 3:
        raise ValueError(f"Expected [B,3,H,W] or [3,H,W], got {tuple(image.shape)}")
    key = ("rgb2gray", image.device, image.dtype)
    weights = _KERNEL_CACHE.get(key)
    if weights is None:
        weights = torch.tensor([0.2989, 0.5870, 0.1140], device=image.device, dtype=image.dtype).view(1, 3, 1, 1)
        _KERNEL_CACHE[key] = weights
    return (image[:, :3] * weights).sum(dim=1, keepdim=True)


def _gaussian(gray: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = int(torch.ceil(torch.tensor(3.0 * sigma)).item())
    key_h = (f"gauss_h_{sigma}", gray.device, gray.dtype)
    key_v = (f"gauss_v_{sigma}", gray.device, gray.dtype)
    kh = _KERNEL_CACHE.get(key_h)
    kv = _KERNEL_CACHE.get(key_v)
    if kh is None or kv is None:
        coords = torch.arange(-radius, radius + 1, device=gray.device, dtype=gray.dtype)
        k1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        k1d = k1d / k1d.sum()
        kh = k1d.view(1, 1, 1, -1)
        kv = k1d.view(1, 1, -1, 1)
        _KERNEL_CACHE[key_h] = kh
        _KERNEL_CACHE[key_v] = kv
    blurred_x = F.conv2d(F.pad(gray, (radius, radius, 0, 0), mode="reflect"), kh)
    return F.conv2d(F.pad(blurred_x, (0, 0, radius, radius), mode="reflect"), kv)


def _sobel(gray: torch.Tensor) -> torch.Tensor:
    key = ("sobel_xy", gray.device, gray.dtype)
    kernels = _KERNEL_CACHE.get(key)
    if kernels is None:
        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=gray.device,
            dtype=gray.dtype,
        ) / 8.0
        ky = kx.t()
        kernels = torch.stack([kx, ky], dim=0).unsqueeze(1)  # [2, 1, 3, 3]
        _KERNEL_CACHE[key] = kernels
    padded = F.pad(gray, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(padded, kernels)


def apply_filter_arm(image: torch.Tensor, arm: str) -> torch.Tensor:
    """Apply a named differentiable filter arm to a ``[B, 3, H, W]`` (or ``[3, H, W]``) image."""
    arm_key = str(arm).strip().lower()
    if arm_key not in VALID_FILTER_ARMS:
        raise ValueError(f"Unknown filter_loss_arm {arm!r}; expected one of {VALID_FILTER_ARMS}")
    gray = _grayscale(image)
    if arm_key == "gaussian1":
        return _gaussian(gray, 1.0)
    if arm_key == "gaussian2":
        return _gaussian(gray, 2.0)
    if arm_key == "dog":
        return _gaussian(gray, 1.0) - _gaussian(gray, 2.0)
    if arm_key in ("sobel", "gradient"):
        return _sobel(gray)
    # filterbank: [gaussian1, dog, sobel_x, sobel_y]
    g1 = _gaussian(gray, 1.0)
    dog = g1 - _gaussian(gray, 2.0)
    return torch.cat([g1, dog, _sobel(gray)], dim=1)


def compute_filter_loss(
    rendered: torch.Tensor,
    target: torch.Tensor,
    arm: str,
    *,
    normalize: bool = True,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Compute normalized L1 loss in the requested image-filter space."""
    f_ren = apply_filter_arm(rendered, arm)
    f_tgt = apply_filter_arm(target, arm)
    diff = (f_ren - f_tgt).abs()
    if normalize:
        with torch.no_grad():
            scale = f_tgt.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(eps)
        diff = diff / scale
    return diff.mean()
