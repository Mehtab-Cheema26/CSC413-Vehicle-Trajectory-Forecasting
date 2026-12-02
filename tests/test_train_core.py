from copy import deepcopy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from filelock import FileLock
from scripts import run_initial_experiments as initial

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train_core", ROOT / "scripts" / "train_core.py")
train_core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_core)


def examples(count, seed):
    rng = np.random.default_rng(seed)
    past = np.zeros((5, 2), dtype=np.float32)
    return [dict(past=past, mask=np.ones(5, dtype=np.float32), scene="s", category="vehicle.car",
                 future=rng.normal(size=(12, 2)).astype(np.float32)) for _ in range(count)]


class TrainCoreTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs" / "core.json").read_text())
        self.config["training"].update(max_epochs=2, patience=1, batch_size=4)
        # A test split that would crash any loader proves it is never read.
        self.splits = dict(train=examples(8, 0), val=examples(4, 1), test=None)

    def run_all(self, output):
        return train_core.run_experiments(self.splits, self.config, output, "cpu", {"sha256": "x"})

    def test_selects_resumes_and_recovers(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = self.run_all(output)
            self.assertEqual(manifest, json.loads((output / "manifest.json").read_text()))
            for name, entry in manifest["models"].items():
                tuning, final = entry["tuning"], entry["final_runs"]
                self.assertEqual([c["lr"] for c in tuning["candidates"]], [0.001, 0.0003])
                winner = min(tuning["candidates"], key=lambda c: c["best_val_ade"])
                self.assertEqual(tuning["selected_lr"], winner["lr"])
                self.assertEqual([r["seed"] for r in final], [0, 1, 2])
                self.assertEqual(final[0], winner)
                self.assertTrue(all(r["lr"] == winner["lr"] for r in final))
                self.assertTrue(all((output / r["best_checkpoint"]).exists() for r in final))
                self.assertGreater(entry["parameters"], 0)

            # Finished runs are reused without training.
            with mock.patch.object(train_core, "train_model", side_effect=AssertionError("retrained")):
                self.assertEqual(self.run_all(output)["models"], manifest["models"])

            # An interrupted run is retrained from scratch and reproduces its result.
            run = output / manifest["models"]["gru"]["final_runs"][2]["path"]
            partial = run.with_name(run.name + ".partial")
            run.rename(partial)
            (partial / "run.json").unlink()
            self.assertEqual(self.run_all(output)["models"], manifest["models"])
            self.assertFalse(partial.exists())

            # A promoted directory with a shortened history is refused, not trusted.
            history = run / "history.csv"
            history.write_text("".join(history.read_text().splitlines(keepends=True)[:1]))
            with self.assertRaises(RuntimeError):
                self.run_all(output)
            # Failed attempts leave the last successfully published manifest intact.
            self.assertEqual(json.loads((output / "manifest.json").read_text()), manifest)

    def test_source_device_and_checkpoint_identity_guard_reuse(self):
        self.config["training"].update(final_seeds=[0], learning_rates=[0.001], max_epochs=1)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = self.run_all(output)
            run = output / manifest["models"]["gru"]["final_runs"][0]["path"]
            record_path = run / "run.json"
            original = json.loads(record_path.read_text())
            for key, altered in (("source_sha256", {}), ("device", "cuda"), ("threads", 12345)):
                changed = deepcopy(original)
                changed["provenance"][key] = altered
                record_path.write_text(json.dumps(changed))
                with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "sources or runtime"):
                    self.run_all(output)
            record_path.write_text(json.dumps(original))
            checkpoint = run / "best.pt"
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            next(iter(state["model_state_dict"].values())).zero_()
            torch.save(state, checkpoint)
            with self.assertRaisesRegex(RuntimeError, "unverified best checkpoint"):
                self.run_all(output)

    def test_concurrent_launcher_preserves_partial_run_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            partial = output / "gru/lr_0.001/seed_0.partial"
            partial.mkdir(parents=True)
            manifest = output / "manifest.json"
            manifest.write_text("previous manifest")
            with FileLock(output / ".train.lock", timeout=0):
                with self.assertRaisesRegex(RuntimeError, "Another experiment"):
                    self.run_all(output)
            self.assertTrue(partial.is_dir())
            self.assertEqual(manifest.read_text(), "previous manifest")

    def test_rejects_unimplemented_settings_and_invalid_sweeps(self):
        for section, key, value in [
            ("data", "step_seconds", 1.0), ("model", "attention_heads", 8),
            ("training", "loss", "MAE"), ("training", "selection_metric", "test_FDE"),
            ("training", "final_seeds", []), ("training", "final_seeds", [0, 0]),
            ("training", "final_seeds", [1]), ("training", "learning_rates", []),
            ("training", "learning_rates", [0.001, 0.001]),
            ("training", "learning_rates", [float("nan")]),
        ]:
            with self.subTest(section=section, key=key, value=value):
                changed = deepcopy(self.config)
                changed[section][key] = value
                with self.assertRaises(ValueError):
                    train_core.validate_config(changed)

    def test_initial_command_keeps_flat_runs_and_validation_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "initial"
            argv = ["run_initial_experiments", "--output-dir", str(output), "--max-epochs", "1",
                    "--learning-rates", "0.001"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(initial, "load_splits",
                    return_value={**self.splits, "test": []}), mock.patch.object(initial, "audit_splits",
                    return_value={"passed": True}):
                initial.main()
            summary = json.loads((output / "summary.json").read_text())
            self.assertFalse(summary["test_evaluated"])
            for name, run in summary["selected_by_validation_ade"].items():
                self.assertEqual(run["checkpoint"], str(output / f"{name}_lr0.001_seed0" / "best.pt"))
                self.assertAlmostEqual(run["best_val_ade_m"], run["reloaded_val_ade_m"], places=5)
                self.assertTrue(Path(run["checkpoint"]).is_file())


if __name__ == "__main__":
    unittest.main()
