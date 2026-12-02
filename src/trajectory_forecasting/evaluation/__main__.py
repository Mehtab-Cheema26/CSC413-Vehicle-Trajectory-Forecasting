"""Score one trained checkpoint or the constant-velocity baseline on val or test."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

import torch

from trajectory_forecasting.models import ConstantVelocity, GRUForecaster, TemporalTransformer
from trajectory_forecasting.training import load_checkpoint
from trajectory_forecasting.validation import load_splits
from .analysis import evaluate


def _sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_speeds(path, examples):
    lookup = json.loads(path.read_text())
    speeds = []
    for example in examples:
        key = f"{example['instance']}_{example['sample']}"
        if key not in lookup:
            raise ValueError(f"Missing speed entry for {key}")
        value = lookup[key]
        if value is None:
            speeds.append(math.nan)
        elif type(value) in (int, float) and math.isfinite(value) and value >= 0:
            speeds.append(value)
        else:
            raise ValueError(f"Invalid speed for {key}. Expected a nonnegative number or null.")
    return torch.tensor(speeds, dtype=torch.float32)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.pkl"))
    parser.add_argument("--config", type=Path, default=Path("configs/core.json"))
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--model", choices=("cv", "gru", "transformer"), required=True)
    parser.add_argument("--checkpoint", type=Path, help="Best-validation checkpoint of a learned model")
    parser.add_argument("--speeds", type=Path, help="JSON mapping instance_sample to m/s (null if unavailable)")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--predictions", action=argparse.BooleanOptionalAction, default=True,
                        help="Include local-frame forecasts in per-example records")
    args = parser.parse_args(argv)
    if args.model == "cv":
        if args.speeds is None or args.checkpoint is not None:
            parser.error("cv requires --speeds and takes no checkpoint")
    elif args.checkpoint is None or args.speeds is not None:
        parser.error("a learned model requires --checkpoint and takes no external speeds")
    if args.output.exists():
        parser.error("--output must be a new directory")

    examples = load_splits(args.splits)[args.split]
    config = json.loads(args.config.read_text())
    metadata = {
        "model": args.model, "split": args.split, "device": args.device,
        "splits_sha256": _sha256(args.splits), "config_sha256": _sha256(args.config),
        "model_parameters": 0,
    }
    if args.model == "cv":
        model = ConstantVelocity()
        speeds = _read_speeds(args.speeds, examples)
        metadata["speeds_sha256"] = _sha256(args.speeds)
        metadata["unavailable_speeds"] = speeds.isnan().sum().item()
    else:
        model = GRUForecaster() if args.model == "gru" else TemporalTransformer()
        state = load_checkpoint(args.checkpoint, model)
        if state["config"]["scale"] != config["data"]["scale_metres"]:
            raise ValueError("Checkpoint training scale differs from evaluation scale")
        speeds = None
        metadata.update(
            checkpoint_sha256=_sha256(args.checkpoint), epoch=state["epoch"],
            validation_ade_m=state["val_ade"], seed=state["config"]["seed"],
            model_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        )

    summary, rows = evaluate(model, examples, config, speed_mps=speeds, device=args.device,
                             batch_size=args.batch_size, include_predictions=args.predictions)
    summary.update(metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp) / "evaluation"
        staging.mkdir()
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        with (staging / "examples.jsonl").open("w") as handle:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=handle)
        staging.rename(args.output)
    print(json.dumps({"output": str(args.output), **summary["overall"]}))


if __name__ == "__main__":
    main()
