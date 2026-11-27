"""ConstantVelocityHeading expressed directly in the target's +y frame."""

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from .common import SCALE_METRES, TrajectoryModel, validate_inputs


def speeds_from_helper(helper: Any, examples: Sequence[dict], *, device=None) -> Tensor:
    """Use the devkit's actual-timestamp speeds, without consulting future data.

    The saved examples retain the instance and sample identifiers. Call this
    before the dataset wrapper drops them, or provide the speeds separately.
    A devkit NaN means unavailable speed and is handled as zero by the baseline.
    """
    return torch.tensor(
        [helper.get_velocity_for_agent(ex["instance"], ex["sample"]) for ex in examples],
        dtype=torch.float32, device=device,
    )


class ConstantVelocity(TrajectoryModel):
    def forward_scaled(self, past: Tensor, mask: Tensor, *, speed_mps: Tensor | None = None) -> Tensor:
        validate_inputs(past, mask)
        if speed_mps is None:
            raise ValueError("CV requires speed_mps from actual timestamps; splits.pkl does not contain it")
        if speed_mps.shape != (past.shape[0],) or speed_mps.device != past.device:
            raise ValueError("speed_mps must have shape (B,) on the same device as past")
        if not speed_mps.is_floating_point():
            raise ValueError("speed_mps must be floating point")
        if torch.isinf(speed_mps).any() or (speed_mps < 0).any():
            raise ValueError("speed must be nonnegative or NaN (unavailable)")
        speed = torch.nan_to_num(speed_mps, nan=0.0).to(past.dtype)
        times = torch.arange(1, 13, dtype=past.dtype, device=past.device) * 0.5
        forward = speed[:, None] * times[None, :] / SCALE_METRES
        return torch.stack((torch.zeros_like(forward), forward), dim=-1)
