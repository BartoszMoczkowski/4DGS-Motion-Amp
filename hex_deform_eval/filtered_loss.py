"""Differentiable image-space losses shared by rendered and observed images."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

FILTER_ARMS = ("raw", "gaussian1", "gaussian2", "dog", "gradient", "filterbank")


def grayscale(image: torch.Tensor) -> torch.Tensor:
    weights = torch.tensor([0.2989, 0.5870, 0.1140], device=image.device, dtype=image.dtype)
    if image.dim() == 3:
        return (image * weights[:, None, None]).sum(dim=0, keepdim=True)
    if image.dim() == 4:
        return (image * weights[None, :, None, None]).sum(dim=1, keepdim=True)
    raise ValueError(f"Expected [3,H,W] or [B,3,H,W], got {tuple(image.shape)}")


class FilteredImageLoss(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        if arm not in FILTER_ARMS:
            raise ValueError(f"Unknown filter arm: {arm}")
        self.arm = arm
        self.register_buffer("channel_scales", torch.ones(self.channels(arm), 1, 1))

    @staticmethod
    def channels(arm: str) -> int:
        return {"raw": 1, "gaussian1": 1, "gaussian2": 1, "dog": 1, "gradient": 2, "filterbank": 4}[arm]

    @staticmethod
    def _gaussian(image: torch.Tensor, sigma: float) -> torch.Tensor:
        radius = int(torch.ceil(torch.tensor(3.0 * sigma)).item())
        coordinates = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
        kernel = torch.exp(-(coordinates**2) / (2.0 * sigma * sigma))
        kernel = (kernel / kernel.sum()).view(1, 1, 1, -1)
        image = F.conv2d(F.pad(image, (radius, radius, 0, 0), mode="reflect"), kernel)
        kernel = kernel.transpose(-1, -2)
        return F.conv2d(F.pad(image, (0, 0, radius, radius), mode="reflect"), kernel)

    @staticmethod
    def _sobel(image: torch.Tensor) -> torch.Tensor:
        kernel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=image.device, dtype=image.dtype) / 8.0
        kernel_y = kernel_x.t()
        padded = F.pad(image, (1, 1, 1, 1), mode="reflect")
        dx = F.conv2d(padded, kernel_x.view(1, 1, 3, 3))
        dy = F.conv2d(padded, kernel_y.view(1, 1, 3, 3))
        return torch.cat([dx, dy], dim=1)

    def transform(self, image: torch.Tensor) -> torch.Tensor:
        gray = grayscale(image)
        if gray.dim() == 3:
            gray = gray.unsqueeze(0)
        if self.arm == "raw":
            return gray
        if self.arm == "gaussian1":
            return self._gaussian(gray, 1.0)
        if self.arm == "gaussian2":
            return self._gaussian(gray, 2.0)
        if self.arm == "dog":
            return self._gaussian(gray, 1.0) - self._gaussian(gray, 2.0)
        if self.arm == "gradient":
            return self._sobel(gray)
        gaussian = self._gaussian(gray, 1.0)
        dog = gaussian - self._gaussian(gray, 2.0)
        return torch.cat([gaussian, dog, self._sobel(gray)], dim=1)

    def set_channel_scales(self, scales: torch.Tensor) -> None:
        expected = (self.channels(self.arm), 1, 1)
        if tuple(scales.shape) != expected:
            raise ValueError(f"Expected scales {expected}, got {tuple(scales.shape)}")
        self.channel_scales.copy_(scales.clamp_min(1e-6))

    def forward(self, rendered: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        difference = self.transform(rendered) - self.transform(target)
        return (difference / self.channel_scales).abs().mean()
