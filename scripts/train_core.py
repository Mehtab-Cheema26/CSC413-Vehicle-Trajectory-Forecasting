"""Train the core GRU and Transformer experiments described by configs/core.json.

Usage, from the repository root:
    python scripts/train_core.py --splits data/processed/splits.pkl \
        --output results/runs/core --device cpu --threads 1

Each model is trained at the tuning seed with every configured learning rate. The
rate with the lowest best-checkpoint validation ADE wins (ties go to the rate listed
first), that run is kept, and the remaining final seeds are trained at the winning
rate. Only the training and validation splits are read; the test split is audited
with the artifact but never passed to a model.

Runs live in OUTPUT/<model>/lr_<rate>/seed_<seed>. A run trains in a sibling
".partial" directory that is promoted by rename once its history is verified, so
rerunning the same command skips finished runs and restarts interrupted ones from
scratch. An output lock protects partial runs and atomic manifest publication.
Completed runs are reused only with matching training sources, runtime and inputs.
"""

import argparse
import csv
import hashlib
import json
import math
import pickle
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from filelock import FileLock, Timeout  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data import TrajectoryDataset  # noqa: E402
from scripts.run_initial_experiments import MODELS, train_model  # noqa: E402
from trajectory_forecasting.models.common import FORECAST_STEPS, HISTORY_STEPS, SCALE_METRES  # noqa: E402
from trajectory_forecasting.validation import audit_splits, load_splits  # noqa: E402

# These options describe fixed choices in the existing models and data wrapper.
FIXED_DATA = dict(history_steps=HISTORY_STEPS, future_steps=FORECAST_STEPS,
                  step_seconds=0.5, scale_metres=SCALE_METRES)
FIXED_MODEL = dict(width=64, gru_layers=1, transformer_layers=2, attention_heads=4,
                   feedforward_width=128, activation="relu", norm_first=False, dropout=0.1)
FIXED_TRAINING = dict(optimizer="AdamW", selection_metric="validation_ADE_metres",
                      loss="mean over batch and forecast steps of summed xy squared error in scaled units")
TRAINING_SOURCES = (
    "scripts/train_core.py", "scripts/run_initial_experiments.py", "data.py",
    "src/trajectory_forecasting/models/common.py", "src/trajectory_forecasting/models/gru.py",
    "src/trajectory_forecasting/models/transformer.py", "src/trajectory_forecasting/evaluation/metrics.py",
    "src/trajectory_forecasting/training/trainer.py", "src/trajectory_forecasting/training/checkpoint.py",
)
SELECTION_RULE = ("lowest best-checkpoint validation ADE at the tuning seed; "
                  "ties go to the learning rate listed first")


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def validate_config(config):
    training = config["training"]
    for name, contract in (("data", FIXED_DATA), ("model", FIXED_MODEL)):
        if config[name] != contract:
            raise ValueError(f"The implemented {name} settings are {contract}")
    variable = {"batch_size", "weight_decay", "max_epochs", "patience", "learning_rates",
                "tuning_seed", "final_seeds"}
    if set(training) != set(FIXED_TRAINING) | variable or any(
        training.get(key) != value for key, value in FIXED_TRAINING.items()
    ):
        raise ValueError("Unsupported training option, optimizer, selection metric or loss")
    rates = training["learning_rates"]
    if not isinstance(rates, list) or not rates or any(
        type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0 for rate in rates
    ) or len(set(rates)) != len(rates):
        raise ValueError("learning_rates must contain distinct positive finite values")
    seeds = training["final_seeds"]
    if not isinstance(seeds, list) or not seeds or any(
        type(seed) is not int or not 0 <= seed < 2**64 for seed in [*seeds, training["tuning_seed"]]
    ) or len(set(seeds)) != len(seeds) or training["tuning_seed"] not in seeds:
        raise ValueError("final_seeds must contain distinct non-negative integer seeds, including the tuning_seed")
    if any(type(training[key]) is not int or training[key] <= 0
           for key in ("batch_size", "max_epochs", "patience")):
        raise ValueError("batch_size, max_epochs and patience must be positive integers")
    decay = training["weight_decay"]
    if type(decay) not in (float, int) or not math.isfinite(decay) or decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(device):
    status = git("status", "--porcelain")
    return {"git_commit": git("rev-parse", "HEAD"),
            "git_dirty": None if status is None else bool(status),
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "platform": platform.platform(),
            "device": str(torch.device(device)), "threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "source_sha256": {name: file_sha256(ROOT / name) for name in TRAINING_SOURCES}}


def read_run(run_dir, expected, splits_sha256, current):
    """Summarize a finished run, or raise if the directory is not one."""
    try:
        config = json.loads((run_dir / "config.json").read_text())
        with (run_dir / "history.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
            scores = [float(row["val_ade"]) for row in rows]
            if not scores or len(scores) > expected["max_epochs"] or any(
                int(row["epoch"]) != index or not math.isfinite(score) or score < 0
                for index, (row, score) in enumerate(zip(rows, scores), 1)
            ):
                raise ValueError("invalid epoch sequence or validation ADE")
        best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
        record = json.loads((run_dir / "run.json").read_text())
    except Exception as error:  # truncated or missing files all mean the same thing here
        raise RuntimeError(f"{run_dir} is not a complete run ({error})") from error
    runtime = record.get("provenance", {})
    reuse_keys = ("source_sha256", "device", "threads", "torch", "numpy", "python", "platform",
                  "deterministic_algorithms")
    # Replay the trainer's early stopping to prove the history ran to its end.
    best_score, best_epoch, stale = float("inf"), 0, 0
    for epoch, score in enumerate(scores, 1):
        if stale >= expected["patience"]:
            raise RuntimeError(f"{run_dir} has epochs after its stopping point")
        if score < best_score:
            best_score, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
    problems = [message for failed, message in (
        (config != expected or best.get("config") != expected, "was trained with a different configuration"),
        (any(runtime.get(key) != current[key] for key in reuse_keys),
         "has missing or different training sources or runtime"),
        (record.get("best_sha256") != file_sha256(run_dir / "best.pt"), "has an unverified best checkpoint"),
        (record.get("splits_sha256") != splits_sha256, "was trained on a different split artifact"),
        (stale < expected["patience"] and len(scores) != expected["max_epochs"], "stopped before finishing"),
        ((best["epoch"], best["val_ade"]) != (best_epoch, best_score), "has a best.pt that disagrees with history.csv"),
    ) if failed]
    if problems:
        raise RuntimeError(f"{run_dir} {'; '.join(problems)}. Remove it or choose a new --output.")
    return {"seed": expected["seed"], "lr": expected["lr"], "best_epoch": best_epoch,
            "best_val_ade": best_score, "epochs_run": len(scores),
            "stopped_early": len(scores) < expected["max_epochs"],
            "provenance": record["provenance"]}


def train_run(name, seed, lr, splits, training, output, device, splits_sha256, current):
    """Train one model unless a verified finished run already exists; return its summary."""
    run_dir = output / name / f"lr_{lr}" / f"seed_{seed}"
    config = dict(model=name, lr=lr, weight_decay=training["weight_decay"],
                  batch_size=training["batch_size"], max_epochs=training["max_epochs"],
                  patience=training["patience"], seed=seed, scale=SCALE_METRES)
    if not run_dir.exists():
        partial = run_dir.with_name(run_dir.name + ".partial")
        if partial.exists():
            print(f"Discarding interrupted run {partial}")
            shutil.rmtree(partial)
        print(f"Training {name} seed={seed} lr={lr:g}")
        validation = DataLoader(TrajectoryDataset(splits["val"]), batch_size=config["batch_size"])
        train_model(name, splits["train"], validation, config, partial, device)
        write_json(partial / "run.json", {"splits_sha256": splits_sha256,
                                          "best_sha256": file_sha256(partial / "best.pt"),
                                          "provenance": current})
        read_run(partial, config, splits_sha256, current)
        partial.rename(run_dir)
    else:
        print(f"Reusing {run_dir}")
    summary = read_run(run_dir, config, splits_sha256, current)
    relative = run_dir.relative_to(output).as_posix()
    return {**summary, "path": relative, "best_checkpoint": f"{relative}/best.pt"}


def run_experiments(splits, config, output, device="cpu", splits_info=None):
    """Tune, select and train every final seed; write and return the manifest."""
    validate_config(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(output / ".train.lock", timeout=0):
            return _run_locked(splits, config, output, device, splits_info or {})
    except Timeout as error:
        raise RuntimeError(f"Another experiment is using {output}") from error


def _run_locked(splits, config, output, device, splits_info):
    training = config["training"]
    if not splits_info.get("sha256"):
        # Programmatic callers may supply in-memory splits without an artifact.
        pair = (splits["train"], splits["val"])
        splits_info = {**splits_info, "sha256": hashlib.sha256(pickle.dumps(pair, protocol=4)).hexdigest()}
    current = provenance(device)
    manifest_path = output / "manifest.json"

    def run(name, seed, lr):
        return train_run(name, seed, lr, splits, training, output, device, splits_info["sha256"], current)

    models = {}
    for name, model_type in MODELS.items():
        candidates = [run(name, training["tuning_seed"], lr) for lr in training["learning_rates"]]
        selected = min(candidates, key=lambda record: record["best_val_ade"])
        print(f"{name}: selected lr={selected['lr']:g} "
              f"(validation ADE {selected['best_val_ade']:.4f} m at the tuning seed)")
        models[name] = {
            "class": model_type.__name__,
            "parameters": sum(p.numel() for p in model_type().parameters()),
            "tuning": {"seed": training["tuning_seed"], "metric": training["selection_metric"],
                       "rule": SELECTION_RULE, "candidates": candidates,
                       "selected_lr": selected["lr"]},
            "final_runs": [run(name, seed, selected["lr"]) for seed in training["final_seeds"]],
        }
    manifest = {"schema_version": 1, "config": config,
                "splits": {**splits_info, "train_examples": len(splits["train"]),
                           "val_examples": len(splits["val"]), "test_used": False},
                "provenance": {**current, "command": sys.argv},
                "models": models}
    write_json(manifest_path, manifest)
    print(f"Wrote {manifest_path}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.pkl"))
    parser.add_argument("--output", type=Path, default=Path("results/runs/core"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "core.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    splits = load_splits(args.splits)
    report = audit_splits(splits)
    if not report["passed"]:
        raise SystemExit("Split audit failed:\n" + "\n".join(report["errors"][:20]))
    splits_info = {"path": str(args.splits), "bytes": args.splits.stat().st_size,
                   "sha256": hashlib.sha256(args.splits.read_bytes()).hexdigest()}
    config = json.loads(args.config.read_text(encoding="utf-8"))
    run_experiments(splits, config, args.output, args.device, splits_info)


if __name__ == "__main__":
    main()
