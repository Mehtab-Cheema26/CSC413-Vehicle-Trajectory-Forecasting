import csv
import hashlib
import json
import math
from copy import deepcopy
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.report_results import publish
from scripts.train_core import run_experiments
from trajectory_forecasting.evaluation.analysis import evaluate
from trajectory_forecasting.evaluation.__main__ import main
from trajectory_forecasting.models.common import SCALE_METRES, TrajectoryModel

ROW_KEYS = {"instance", "sample", "scene", "category", "valid_positions", "turning_group",
            "ade_m", "fde_m", "prediction_m"}


@pytest.fixture(scope="module")
def config():
    with open(Path(__file__).parents[1] / "configs" / "core.json") as handle:
        return json.load(handle)


def example(token, *, past_x=(0, 0, 0, 0, 0), mask=(1, 1, 1, 1, 1), future=None,
            scene="scene-0061", category="vehicle.car"):
    """One saved example in metres: 5 history slots (current last) and 12 future steps."""
    past = np.zeros((5, 2), dtype=np.float32)
    past[:, 0] = past_x
    if future is None:
        future = np.zeros((12, 2), dtype=np.float32)
    return {"past": past, "mask": np.array(mask, dtype=np.float32),
            "future": np.asarray(future, dtype=np.float32), "scene": scene,
            "category": category, "instance": token, "sample": "sample-" + token}


def line_to(x, y):
    """Twelve evenly spaced future positions from the origin to the endpoint (x, y)."""
    return np.linspace(0, 1, 13, dtype=np.float32)[1:, None] * np.array([x, y], dtype=np.float32)


def by_instance(rows):
    return {row["instance"]: row for row in rows}


def assert_metrics(entry, n, ade_m, fde_m):
    assert entry["n"] == n
    assert entry["ade_m"] == pytest.approx(ade_m, rel=1e-5)
    assert entry["fde_m"] == pytest.approx(fde_m, rel=1e-5)


def assert_empty(entry):
    assert entry["n"] == 0
    assert entry["ade_m"] is None
    assert entry["fde_m"] is None


class StayAtOrigin(TrajectoryModel):
    def forward_scaled(self, past, mask, *, speed_mps=None):
        return torch.zeros(past.shape[0], 12, 2)


class RepeatPreviousPosition(TrajectoryModel):
    """Predicts the position before the current one, in the units it was given."""

    def forward_scaled(self, past, mask, *, speed_mps=None):
        return past[:, 3:4].repeat(1, 12, 1)


class SidewaysAtSpeed(TrajectoryModel):
    """Predicts (speed, 0) metres at every step, so each error exposes the speed used."""

    def forward_scaled(self, past, mask, *, speed_mps=None):
        if speed_mps is None or speed_mps.shape != (past.shape[0],):
            raise ValueError("speed_mps must be sliced to the minibatch")
        prediction = torch.zeros(past.shape[0], 12, 2)
        prediction[:, :, 0] = speed_mps[:, None] / SCALE_METRES
        return prediction


class SumAndCountHistory(TrajectoryModel):
    """Predicts (sum of observed x in metres, number of observed positions) at every step."""

    def forward_scaled(self, past, mask, *, speed_mps=None):
        observed_x = (past[:, :, 0] * mask).sum(dim=1)
        observed_count = mask.sum(dim=1) / SCALE_METRES
        return torch.stack((observed_x, observed_count), dim=-1)[:, None].repeat(1, 12, 1)


def test_horizons_average_the_prefix_and_stop_at_its_endpoint(config):
    steps = np.arange(1, 13)
    examples = [example("near", future=line_to(0, 12)), example("far", future=line_to(0, 24))]
    summary, rows = evaluate(StayAtOrigin(), examples, config)

    # Step errors are 1..12 m and 2..24 m, so every prefix has a different mean and endpoint.
    for seconds, last_step in (("2", 4), ("4", 8), ("6", 12)):
        prefix_mean = steps[:last_step].mean()
        assert_metrics(summary["horizons"][seconds], 2, 1.5 * prefix_mean, 1.5 * last_step)
    assert set(summary["horizons"]) == {"2", "4", "6"}
    assert_metrics(summary["overall"], 2, 9.75, 18)
    assert by_instance(rows)["near"]["ade_m"] == pytest.approx(6.5)
    assert by_instance(rows)["far"]["fde_m"] == pytest.approx(24)


def test_errors_are_in_metres_and_weighted_by_example_across_unequal_minibatches(config):
    sizes = [1, 2, 3, 4, 10]
    # The model repeats (-d, 0) m and the truth sits at (3d, 3d) m: a 3-4-5 triangle of 5d m.
    examples = [example(f"agent-{d}", past_x=(0, 0, 0, -d, 0), future=np.full((12, 2), 3 * d))
                for d in sizes]
    summary, rows = evaluate(RepeatPreviousPosition(), examples, config, batch_size=2)

    assert [by_instance(rows)[f"agent-{d}"]["ade_m"] for d in sizes] == pytest.approx(
        [5 * d for d in sizes], rel=1e-5)
    # Averaging the three minibatch means (7.5, 17.5, 50) would give 25 instead of 20.
    assert_metrics(summary["overall"], 5, 20, 20)


def test_speeds_follow_example_order_and_predictions_are_optional(config):
    speeds = torch.tensor([1., 2., 3., 4., 10.])
    examples = [example(f"agent-{i}") for i in range(5)]
    summary, rows = evaluate(SidewaysAtSpeed(), examples, config, speed_mps=speeds, batch_size=2)

    assert len(rows) == 5
    for i, speed in enumerate(speeds.tolist()):
        row = by_instance(rows)[f"agent-{i}"]
        assert set(row) == ROW_KEYS
        assert row["sample"] == f"sample-agent-{i}"
        assert row["fde_m"] == pytest.approx(speed)
        prediction = torch.as_tensor(row["prediction_m"], dtype=torch.float32)
        torch.testing.assert_close(prediction, torch.tensor([speed, 0.]).repeat(12, 1))

    lean_summary, lean_rows = evaluate(SidewaysAtSpeed(), examples, config, speed_mps=speeds,
                                       batch_size=2, include_predictions=False)
    assert all(set(row) == ROW_KEYS - {"prediction_m"} for row in lean_rows)
    assert lean_summary["overall"] == summary["overall"]


def test_history_cutoff_hides_only_older_points_on_a_fixed_complete_cohort(config):
    examples = [
        example("complete-a", past_x=(8, 4, 2, 1, 0)),
        example("complete-b", past_x=(80, 40, 20, 10, 0)),
        example("short", past_x=(0, 0, 2, 1, 0), mask=(0, 0, 1, 1, 1)),
    ]
    summary, rows = evaluate(SumAndCountHistory(), examples, config)

    # Per cutoff: (sum of the newest x values, positions kept) for complete-a and complete-b.
    expected = {"0.5": [(1, 2), (10, 2)], "1": [(3, 3), (30, 3)], "2": [(15, 5), (150, 5)]}
    assert set(summary["history_ablation"]) == set(expected)
    for seconds, predictions in expected.items():
        error = sum(math.hypot(x, count) for x, count in predictions) / 2
        assert_metrics(summary["history_ablation"][seconds], 2, error, error)

    # The ablation never leaks into the ordinary results, which keep each example's own mask.
    rows = by_instance(rows)
    assert [rows[name]["valid_positions"] for name in ("complete-a", "complete-b", "short")] == [5, 5, 3]
    assert rows["complete-a"]["ade_m"] == pytest.approx(math.hypot(15, 5), rel=1e-5)
    assert rows["short"]["ade_m"] == pytest.approx(math.hypot(3, 3), rel=1e-5)
    overall = (math.hypot(15, 5) + math.hypot(150, 5) + math.hypot(3, 3)) / 3
    assert_metrics(summary["overall"], 3, overall, overall)


def test_turning_scene_and_category_groups_use_the_true_future_and_raw_names(config):
    examples = [
        example("ahead", future=line_to(0, 30)),
        example("right", future=line_to(30, 30), scene="scene-0103"),
        example("left", future=line_to(-30, 30), scene="scene-0103", category="vehicle.truck"),
        example("parked", future=line_to(1, 1), category="vehicle.bus.rigid"),
    ]
    summary, rows = evaluate(StayAtOrigin(), examples, config)

    groups = {name: row["turning_group"] for name, row in by_instance(rows).items()}
    assert groups == {"ahead": "straight", "right": "turning", "left": "turning",
                      "parked": "low_displacement"}
    assert_metrics(summary["turning"]["straight"], 1, 16.25, 30)
    assert_metrics(summary["turning"]["turning"], 2, 16.25 * math.sqrt(2), 30 * math.sqrt(2))
    assert summary["turning"]["low_displacement"]["n"] == 1
    assert {name: entry["n"] for name, entry in summary["scenes"].items()} == {
        "scene-0061": 2, "scene-0103": 2}
    assert {name: entry["n"] for name, entry in summary["categories"].items()} == {
        "vehicle.car": 2, "vehicle.truck": 1, "vehicle.bus.rigid": 1}
    assert_metrics(summary["categories"]["vehicle.truck"], 1,
                   16.25 * math.sqrt(2), 30 * math.sqrt(2))


def test_empty_subgroups_report_zero_examples_and_no_metrics(config):
    examples = [example("short", mask=(0, 0, 0, 1, 1), future=line_to(0, 30))]
    summary, rows = evaluate(StayAtOrigin(), examples, config)

    assert_metrics(summary["overall"], 1, 16.25, 30)
    assert_metrics(summary["turning"]["straight"], 1, 16.25, 30)
    assert_empty(summary["turning"]["turning"])
    assert_empty(summary["turning"]["low_displacement"])
    for seconds in ("0.5", "1", "2"):
        assert_empty(summary["history_ablation"][seconds])
    assert set(summary["scenes"]) == {"scene-0061"}
    assert set(summary["categories"]) == {"vehicle.car"}
    assert rows[0]["valid_positions"] == 2


def test_turn_boundaries_use_inclusive_displacement_and_strict_angle(config):
    # x = y gives an exactly representable angle against a 45-degree threshold.
    config = deepcopy(config)
    config["evaluation"]["turn_absolute_endpoint_angle_degrees"] = 45
    examples = [
        example("at-distance", future=line_to(0, 5)),
        example("at-angle", future=line_to(6, 6)),
        example("over-angle", future=line_to(6.01, 6)),
    ]
    _, rows = evaluate(StayAtOrigin(), examples, config)
    assert [r["turning_group"] for r in rows] == ["straight", "straight", "turning"]


def test_cv_cli_joins_by_token_and_handles_unknown_speed(tmp_path):
    examples = [example("second"), example("unknown"), example("first")]
    split = tmp_path / "splits.pkl"
    split.write_bytes(pickle.dumps({"val": examples}, protocol=4))
    lookup = {"first_sample-first": 2, "second_sample-second": 4, "unknown_sample-unknown": None}
    speeds = tmp_path / "speeds.json"
    speeds.write_text(json.dumps(lookup))
    output = tmp_path / "evaluation"
    main(["--split", "val", "--model", "cv", "--splits", str(split), "--speeds", str(speeds),
          "--batch-size", "2", "--output", str(output)])
    summary = json.loads((output / "summary.json").read_text())
    rows = [json.loads(line) for line in (output / "examples.jsonl").read_text().splitlines()]
    assert summary["unavailable_speeds"] == 1
    assert [(r["instance"], r["fde_m"]) for r in rows] == [
        ("second", 24), ("unknown", 0), ("first", 12)]
    assert_metrics(summary["overall"], 3, 6.5, 12)


def test_publish_scores_frozen_checkpoints_and_writes_six_csvs(tmp_path, config):
    config = deepcopy(config)
    config["training"].update(max_epochs=1, learning_rates=[0.001], final_seeds=[0])
    splits = {
        role: [example(f"{role}-car", future=line_to(0, 6)),
               example(f"{role}-bus", future=line_to(6, 6), scene="second", category="vehicle.bus.rigid")]
        for role in ("train", "val", "test")
    }
    split_file = tmp_path / "splits.pkl"
    split_file.write_bytes(pickle.dumps(splits, protocol=4))
    digest = hashlib.sha256(split_file.read_bytes()).hexdigest()
    run_dir = tmp_path / "runs"
    run_experiments(splits, config, run_dir, "cpu", {"sha256": digest})
    speeds = {f"{ex['instance']}_{ex['sample']}": 1.0 for cohort in splits.values() for ex in cohort}
    speeds_file = tmp_path / "speeds.json"
    speeds_file.write_text(json.dumps(speeds))

    output = tmp_path / "tables"
    publish(run_dir / "manifest.json", split_file, speeds_file, output)
    assert {path.name for path in output.iterdir()} == {
        "learning_curves.csv", "motion_endpoints.csv", "per_seed.csv",
        "summary.csv", "test_examples.csv", "tuning.csv",
    }
    with (output / "summary.csv").open(newline="") as handle:
        rows = {(r["model"], r["subset"], r["group"]): r for r in csv.DictReader(handle)
                if r["split"] == "test"}
    for model in ("cv", "gru", "transformer"):
        assert rows[model, "overall", "all"]["n"] == "2"
        bus = rows[model, "categories", "vehicle.bus.rigid"]
        assert bus["n"] == "1"
        assert bus["ade_m"] == rows[model, "scenes", "second"]["ade_m"]
    assert float(rows["cv", "categories", "vehicle.car"]["fde_m"]) == pytest.approx(0)
    assert float(rows["cv", "categories", "vehicle.bus.rigid"]["fde_m"]) == pytest.approx(6)
