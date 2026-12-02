"""Score frozen core runs and write the six evaluation and training CSV tables."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import tempfile
from pathlib import Path

import torch

from trajectory_forecasting.evaluation.__main__ import main as evaluate_run
from trajectory_forecasting.validation import load_splits

NAMES = {"cv": "CV", "gru": "GRU", "transformer": "Transformer"}
GROUPS = ("horizons", "history_ablation", "turning", "scenes", "categories")


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score_table(summary):
    yield "overall", "all", summary["overall"]
    for subset in GROUPS:
        for group, scores in summary[subset].items():
            yield subset, group, scores


def publish(manifest_file, splits_file, speeds_file, output):
    manifest = json.loads(manifest_file.read_text())
    if hashlib.sha256(splits_file.read_bytes()).hexdigest() != manifest["splits"]["sha256"]:
        raise ValueError("Evaluation splits must match the artifact used for training")
    models = manifest["models"]
    # Freeze the architecture and illustrative checkpoint before loading test scores.
    selected = min(models, key=lambda m: statistics.mean(r["best_val_ade"] for r in models[m]["final_runs"]))
    representative = manifest["config"]["training"]["tuning_seed"]
    required_seeds = manifest["config"]["training"]["final_seeds"]
    means, raw, tuning, histories = {}, [], [], []
    jobs = [("cv", None)]
    for model, info in models.items():
        if [r["seed"] for r in info["final_runs"]] != required_seeds:
            raise ValueError(f"Incomplete final seeds for {model}")
        jobs.extend((model, r) for r in info["final_runs"])
        for run in info["tuning"]["candidates"]:
            tuning.append(dict(model=model, seed=run["seed"], lr=run["lr"], epochs=run["epochs_run"],
                               best_epoch=run["best_epoch"], val_ade_m=run["best_val_ade"],
                               selected=run["lr"] == info["tuning"]["selected_lr"]))
        for run in {r["path"]: r for r in info["tuning"]["candidates"] + info["final_runs"]}.values():
            path = manifest_file.parent / run["path"] / "history.csv"
            with path.open(newline="") as handle:
                histories.extend(dict(model=model, seed=run["seed"], lr=run["lr"], **row)
                                 for row in csv.DictReader(handle))

    output.mkdir(parents=True, exist_ok=True)
    example_rows = []
    endpoints = []
    truth = {(ex["instance"], ex["sample"]): ex for ex in load_splits(splits_file)["test"]}
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        config_file = temp / "config.json"
        config_file.write_text(json.dumps(manifest["config"]))
        for split in ("val", "test"):
            for model, run in jobs:
                seed = run["seed"] if run is not None else None
                location = temp / f"{split}-{model}-{seed}"
                args = ["--checkpoint", str(manifest_file.parent / run["best_checkpoint"])] if run else ["--speeds", str(speeds_file)]
                if split == "val":
                    args.append("--no-predictions")
                evaluate_run(["--split", split, "--splits", str(splits_file), "--config", str(config_file),
                              "--model", model, "--output", str(location), "--device", "cpu", *args])
                summary = json.loads((location / "summary.json").read_text())
                if run and (summary["seed"] != seed or summary["epoch"] != run["best_epoch"]
                            or summary["validation_ade_m"] != run["best_val_ade"]):
                    raise ValueError(f"Unexpected checkpoint identity at {run['best_checkpoint']}")
                if split == "val" and run and not math.isclose(summary["overall"]["ade_m"], run["best_val_ade"], abs_tol=1e-5):
                    raise ValueError(f"Reloaded {model} seed {seed} fails validation ADE reproduction")
                for subset, group, scores in score_table(summary):
                    raw.append(dict(split=split, model=model, seed=seed, subset=subset, group=group, **scores))
                    means.setdefault((split, model, subset, group), []).append(scores)
                if split == "test":
                    items = [json.loads(line) for line in (location / "examples.jsonl").read_text().splitlines()]
                    by_key = {(row["instance"], row["sample"]): row for row in items}
                    if by_key.keys() != truth.keys():
                        raise ValueError("Predictions and annotations have different window identifiers")
                    for group in summary["turning"]:
                        keys = [k for k, row in by_key.items() if row["turning_group"] == group]
                        if keys:
                            actual = statistics.mean(math.hypot(*truth[k]["future"][-1]) for k in keys)
                            forecast = statistics.mean(math.hypot(*by_key[k]["prediction_m"][-1]) for k in keys)
                            endpoints.append(dict(model=model, seed=seed, group=group, n=len(keys),
                                                  vehicles=len({k[0] for k in keys}), observed_m=actual,
                                                  predicted_m=forecast, signed_distance_bias_m=forecast - actual))
                    if model == selected and seed == representative:
                        ranked = sorted(by_key, key=lambda key: (by_key[key]["ade_m"], key))
                        for label, key in (("Lowest ADE", ranked[0]), ("Highest ADE", ranked[-1])):
                            row = by_key[key]
                            example_rows.append(dict(label=label, model=NAMES[model], seed=seed,
                                                     scene=row["scene"], category=row["category"],
                                                     instance=key[0], sample=key[1],
                                                     ade_m=row["ade_m"], fde_m=row["fde_m"]))
        aggregate = []
        for (split, model, subset, group), entries in means.items():
            if len({e["n"] for e in entries}) != 1:
                raise ValueError("Seed scores have different cohort sizes")
            count = entries[0]["n"]
            row = dict(split=split, model=model, subset=subset, group=group, n=count, runs=len(entries))
            for metric in ("ade_m", "fde_m"):
                values = [e[metric] for e in entries]
                row[metric] = statistics.mean(values) if count else None
                row[metric + "_sd"] = statistics.stdev(values) if count and len(values) > 1 else None
            aggregate.append(row)

        csv_file(output / "summary.csv", aggregate)
        csv_file(output / "per_seed.csv", raw)
        csv_file(output / "tuning.csv", tuning)
        csv_file(output / "learning_curves.csv", histories)
        csv_file(output / "test_examples.csv", example_rows)
        csv_file(output / "motion_endpoints.csv", endpoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("results/runs/core/manifest.json"))
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.pkl"))
    parser.add_argument("--speeds", type=Path, default=Path("data/processed/speeds.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    publish(args.manifest, args.splits, args.speeds, args.output)


if __name__ == "__main__":
    main()
