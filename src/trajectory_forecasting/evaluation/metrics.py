"""Single-trajectory displacement errors for fully observed futures."""

import torch
from torch import Tensor


def displacement_errors(prediction: Tensor, target: Tensor) -> Tensor:
    """Euclidean error at every example and forecast step, in metres."""
    if prediction.ndim != 3 or prediction.shape[-1] != 2 or not prediction.shape[0] or not prediction.shape[1]:
        raise ValueError("prediction must have shape (B, H, 2) with B and H nonempty")
    if target.shape != prediction.shape or target.device != prediction.device:
        raise ValueError("target must match prediction shape and device")
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise ValueError("positions must be floating point")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("positions must be finite")
    return torch.linalg.vector_norm(prediction - target, dim=-1)


def average_displacement_error(prediction: Tensor, target: Tensor) -> Tensor:
    """Mean Euclidean position error over examples and forecast steps, in metres."""
    return displacement_errors(prediction, target).mean()


def final_displacement_error(prediction: Tensor, target: Tensor) -> Tensor:
    """Mean Euclidean position error at the final forecast step, in metres."""
    return displacement_errors(prediction, target)[:, -1].mean()
