"""Shared, explicit units and validation for target-only forecasting models."""

import math

import torch
from torch import Tensor, nn

SCALE_METRES = 10.0
HISTORY_STEPS = 5
FORECAST_STEPS = 12


def validate_inputs(past: Tensor, mask: Tensor) -> Tensor:
    """Return a boolean mask; validity comes from the mask, never xy values."""
    if past.ndim != 3 or past.shape[1:] != (HISTORY_STEPS, 2):
        raise ValueError("past must have shape (B, 5, 2)")
    if not past.is_floating_point() or past.shape[0] == 0:
        raise ValueError("past must be floating point with a nonempty batch")
    if mask.shape != past.shape[:2] or mask.device != past.device:
        raise ValueError("mask must have shape (B, 5) on the same device as past")
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("mask must contain only zeros and ones")
    valid = mask.bool()
    if not valid[:, -1].all():
        raise ValueError("the current observation must always be valid")
    if not torch.isfinite(past[valid]).all():
        raise ValueError("valid observations must be finite")
    return valid


class TrajectoryModel(nn.Module):
    """forward returns metres; forward_scaled returns positions divided by 10 m."""

    def forward(self, past: Tensor, mask: Tensor, *, speed_mps: Tensor | None = None) -> Tensor:
        return self.forward_scaled(past, mask, speed_mps=speed_mps) * SCALE_METRES

    def forward_scaled(self, past: Tensor, mask: Tensor, *, speed_mps: Tensor | None = None) -> Tensor:
        raise NotImplementedError


class PositionTimeEmbedding(nn.Module):
    """Keep nominal times [-4,-3,-2,-1,0] even after observations are masked."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.projection = nn.Linear(2, width)
        times = torch.arange(-4, 1, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
        encoding = torch.zeros(HISTORY_STEPS, width)
        encoding[:, 0::2] = torch.sin(times * frequencies)
        encoding[:, 1::2] = torch.cos(times * frequencies[:width // 2])
        self.register_buffer("time_encoding", encoding)

    def forward(self, past: Tensor, valid: Tensor) -> Tensor:
        clean_past = past.masked_fill(~valid.unsqueeze(-1), 0)
        return self.projection(clean_past) + self.time_encoding


def trajectory_head() -> nn.Sequential:
    return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 24))
