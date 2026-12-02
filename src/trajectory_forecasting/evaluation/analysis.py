"""Evaluate target-only models on the same nuScenes examples, in metres."""

import math

import torch
from torch.utils.data import DataLoader

from data import S, TrajectoryDataset
from trajectory_forecasting.models.common import FORECAST_STEPS, HISTORY_STEPS, SCALE_METRES
from .metrics import displacement_errors


def _summary(errors):
    if len(errors) == 0:
        return {"n": 0, "ade_m": None, "fde_m": None}
    # Work over examples directly so a short final batch gets its actual weight.
    return {
        "n": len(errors),
        "ade_m": errors.mean().item(),
        "fde_m": errors[:, -1].mean().item(),
    }


def _turning_group(endpoint, min_distance, min_angle):
    x, y = endpoint.tolist()
    if math.hypot(x, y) < min_distance:
        return "low_displacement"
    # nuScenes agent coordinates place the current heading on the +y axis.
    return "turning" if abs(math.degrees(math.atan2(x, y))) > min_angle else "straight"


def _predict(model, examples, speed_mps, keep, batch_size, device):
    predictions, targets = [], []
    offset = 0
    loader = DataLoader(TrajectoryDataset(examples), batch_size=batch_size, shuffle=False)
    for batch in loader:
        past, mask = batch["past"].to(device), batch["mask"].to(device)
        target = batch["future"] * S
        if target.shape != (len(past), FORECAST_STEPS, 2):
            raise ValueError("Evaluation requires twelve observed future positions per example")
        if keep < HISTORY_STEPS:
            mask[:, :-keep] = 0
            past[:, :-keep] = 0
        kwargs = {}
        if speed_mps is not None:
            kwargs["speed_mps"] = speed_mps[offset:offset + len(past)].to(device)
        predictions.append(model(past, mask, **kwargs).cpu())
        targets.append(target)
        offset += len(past)
    return torch.cat(predictions), torch.cat(targets)


@torch.inference_mode()
def evaluate(model, examples, config, *, speed_mps=None, batch_size=32, device="cpu",
             include_predictions=True):
    """Return pooled metrics and one traceable record per example in input order.

    Supply actual-timestamp speeds aligned to these examples for constant velocity.
    History ablations keep weights fixed and include only originally complete histories.
    """
    spec = config["evaluation"]
    data = config["data"]
    if (data["scale_metres"] != S or S != SCALE_METRES or data["history_steps"] != HISTORY_STEPS
            or data["future_steps"] != FORECAST_STEPS or data["step_seconds"] != 0.5):
        raise ValueError("Evaluation config disagrees with the fixed dataset/model units or time grid")
    if len(examples) == 0 or batch_size < 1:
        raise ValueError("Evaluation needs examples and a positive batch size")
    if speed_mps is not None and speed_mps.shape != (len(examples),):
        raise ValueError("speed_mps needs one entry per example")
    keys = [(ex["instance"], ex["sample"]) for ex in examples]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate instance/sample keys in evaluation split")

    model = model.to(device)
    model.eval()
    prediction, target = _predict(model, examples, speed_mps, HISTORY_STEPS, batch_size, device)
    errors = displacement_errors(prediction, target).double()
    horizon_results = {}
    for seconds in spec["forecast_horizons_seconds"]:
        steps = seconds / data["step_seconds"]
        if not steps.is_integer() or not 1 <= steps <= FORECAST_STEPS:
            raise ValueError("Forecast horizon is outside the model's time grid")
        horizon_results[f"{seconds:g}"] = _summary(errors[:, :int(steps)])

    min_distance, min_angle = spec["turn_min_displacement_metres"], spec["turn_absolute_endpoint_angle_degrees"]
    if not (math.isfinite(min_distance) and min_distance >= 0 and 0 <= min_angle <= 180):
        raise ValueError("Invalid endpoint displacement or angle threshold")
    labels = [_turning_group(ex["future"][-1], min_distance, min_angle) for ex in examples]
    groups = {"turning": {name: [] for name in ("straight", "turning", "low_displacement")},
              "scenes": {}, "categories": {}}
    complete_indices = []
    rows = []
    for i, ex in enumerate(examples):
        valid_positions = int(ex["mask"].sum())
        if valid_positions == HISTORY_STEPS:
            complete_indices.append(i)
        groups["turning"][labels[i]].append(i)
        groups["scenes"].setdefault(ex["scene"], []).append(i)
        groups["categories"].setdefault(ex["category"], []).append(i)
        row = {
            "instance": ex["instance"], "sample": ex["sample"],
            "scene": ex["scene"], "category": ex["category"], "valid_positions": valid_positions,
            "turning_group": labels[i], "ade_m": errors[i].mean().item(),
            "fde_m": errors[i, -1].item(),
        }
        if include_predictions:
            row["prediction_m"] = prediction[i].tolist()
        rows.append(row)

    complete = [examples[i] for i in complete_indices]
    complete_speeds = speed_mps[complete_indices] if speed_mps is not None else None
    history_results = {}
    for seconds, keep in zip(spec["history_seconds"], spec["history_positions_including_current"], strict=True):
        if not 1 <= keep <= HISTORY_STEPS or (keep - 1) * data["step_seconds"] != seconds:
            raise ValueError("History duration and position count disagree")
        if keep == HISTORY_STEPS or not complete:
            ablated_errors = errors[complete_indices]
        else:
            pred, truth = _predict(model, complete, complete_speeds, keep, batch_size, device)
            ablated_errors = displacement_errors(pred, truth).double()
        history_results[f"{seconds:g}"] = _summary(ablated_errors)

    summary = {"overall": _summary(errors), "horizons": horizon_results,
               "history_ablation": history_results}
    for group_name, members in groups.items():
        summary[group_name] = {label: _summary(errors[indices]) for label, indices in members.items()}
    return summary, rows
