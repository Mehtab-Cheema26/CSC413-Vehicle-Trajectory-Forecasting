"""Train GRU and Transformer on nuScenes mini train/val splits only.

The default learning rates and training settings follow the project proposal.
Each run writes its history and checkpoints to a new output directory. The test
split is never loaded into a DataLoader or used for model selection.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from data import TrajectoryDataset  # noqa: E402
from trajectory_forecasting.evaluation.metrics import average_displacement_error  # noqa: E402
from trajectory_forecasting.models import GRUForecaster, TemporalTransformer  # noqa: E402
from trajectory_forecasting.training import fit, load_checkpoint, seed_everything  # noqa: E402
from trajectory_forecasting.training.trainer import run_epoch  # noqa: E402
from trajectory_forecasting.validation import audit_splits, load_splits  # noqa: E402


MODELS = {"gru": GRUForecaster, "transformer": TemporalTransformer}


def train_model(name, train_examples, validation, config, run_dir, device):
    """Train once and verify the selected checkpoint against its validation history."""
    seed_everything(config["seed"])  # Seed before model initialization and shuffling.
    generator = torch.Generator().manual_seed(config["seed"])
    training = DataLoader(
        TrajectoryDataset(train_examples), batch_size=config["batch_size"],
        shuffle=True, generator=generator,
    )
    model = MODELS[name]()
    history = fit(
        model, training, validation, config=config, output_dir=run_dir,
        device=device, ade_fn=average_displacement_error,
    )
    best = min(history, key=lambda row: row["val_ade"])
    state = load_checkpoint(run_dir / "best.pt", model, device=device)
    _, reloaded_ade = run_epoch(
        model, validation, device, config["scale"],
        ade_fn=average_displacement_error,
    )
    if state["epoch"] != best["epoch"] or not math.isclose(
        reloaded_ade, best["val_ade"], rel_tol=0, abs_tol=1e-5,
    ):
        raise AssertionError(f"Best checkpoint did not reproduce validation ADE: {run_dir}")
    return {
        "model": name, "learning_rate": config["lr"], "seed": config["seed"],
        "epochs_run": len(history), "best_epoch": best["epoch"],
        "best_val_ade_m": best["val_ade"],
        "reloaded_val_ade_m": reloaded_ade,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint": str(run_dir / "best.pt"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.pkl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-3, 3e-4])
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if any(not math.isfinite(rate) or rate <= 0 for rate in args.learning_rates):
        parser.error("learning rates must be positive and finite")
    if args.max_epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("epochs, patience, and batch size must be positive")

    splits = load_splits(args.splits)
    audit = audit_splits(splits)
    if not audit["passed"]:
        raise ValueError(f"Split audit failed: {audit['errors']}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results = []
    validation = DataLoader(TrajectoryDataset(splits["val"]), batch_size=args.batch_size)

    for name in MODELS:
        for rate in args.learning_rates:
            run_dir = args.output_dir / f"{name}_lr{rate:g}_seed{args.seed}"
            config = {
                "lr": rate, "weight_decay": 1e-4, "batch_size": args.batch_size,
                "max_epochs": args.max_epochs, "patience": args.patience,
                "seed": args.seed, "scale": 10.0,
            }
            result = train_model(name, splits["train"], validation, config, run_dir, args.device)
            results.append(result)
            print(json.dumps(result), flush=True)

    selected = {
        name: min((run for run in results if run["model"] == name),
                  key=lambda run: run["best_val_ade_m"])
        for name in MODELS
    }
    summary = {
        "splits": {name: len(examples) for name, examples in splits.items()},
        "test_evaluated": False,
        "runs": results,
        "selected_by_validation_ade": selected,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Selected by validation ADE:", json.dumps(selected), flush=True)


if __name__ == "__main__":
    main()
