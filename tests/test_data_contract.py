from copy import deepcopy
import io
from pathlib import Path
import pickle

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from data import S, TrajectoryDataset, build_past
from trajectory_forecasting.models.common import SCALE_METRES
from trajectory_forecasting.validation import ArrayOnlyUnpickler, audit_splits, load_splits


def example(scene, token):
    return {"past": np.zeros((5, 2), dtype=np.float32), "mask": np.ones(5, dtype=np.float32),
            "future": np.full((12, 2), 20, dtype=np.float32), "scene": scene,
            "category": "vehicle.car", "instance": token, "sample": token}


def test_existing_preprocessing_chronology_and_mask():
    raw = np.array([[-1, -2], [-3, -4]], dtype=np.float32)
    past, mask = build_past(raw)
    np.testing.assert_array_equal(past, [[0, 0], [0, 0], [-3, -4], [-1, -2], [0, 0]])
    np.testing.assert_array_equal(mask, [0, 0, 1, 1, 1])


def test_devkit_empty_history_has_only_current_observation():
    past, mask = build_past(np.array([]))
    np.testing.assert_array_equal(past, np.zeros((5, 2)))
    np.testing.assert_array_equal(mask, [0, 0, 0, 0, 1])


def test_existing_dataset_normalizes_once_and_preserves_real_zeros():
    raw = example("s1", "a")
    raw["past"][0] = [10, 20]
    item = TrajectoryDataset([raw])[0]
    assert S == SCALE_METRES == 10
    torch.testing.assert_close(item["past"][0], torch.tensor([1., 2.]))
    torch.testing.assert_close(item["future"], torch.full((12, 2), 2.))
    assert torch.all(item["mask"] == 1)
    assert raw["future"][0, 0] == 20  # normalization does not mutate the artifact


def test_auditor_detects_leakage_and_bad_arrays():
    splits = {s: [example("scene-" + s, s)] for s in ["train", "val", "test"]}
    assert audit_splits(splits, check_proposal=False)["passed"]
    leaked = deepcopy(splits)
    leaked["val"][0] = deepcopy(leaked["train"][0])
    result = audit_splits(leaked, check_proposal=False)
    assert not result["passed"]
    assert any("shared scenes" in error for error in result["errors"])
    broken = deepcopy(splits)
    broken["train"][0]["future"] = np.zeros((11, 2), dtype=np.float32)
    assert not audit_splits(broken, check_proposal=False)["passed"]


def test_restricted_loader_rejects_arbitrary_globals():
    payload = pickle.dumps(Path("unused"))
    with pytest.raises(pickle.UnpicklingError, match="Unsupported pickle global"):
        ArrayOnlyUnpickler(io.BytesIO(payload)).load()


def test_supplied_artifact_and_all_dataloader_batches():
    path = Path("data/processed/splits.pkl")
    if not path.exists():
        pytest.skip("Local dataset is deliberately excluded from Git; synthetic tests still run")
    splits = load_splits(path)
    report = audit_splits(splits)
    assert report["passed"], report["errors"]
    for name, examples in splits.items():
        count = 0
        for batch in DataLoader(TrajectoryDataset(examples), batch_size=32, shuffle=False):
            n = batch["past"].shape[0]
            assert batch["past"].shape == (n, 5, 2)
            assert batch["mask"].shape == (n, 5)
            assert batch["future"].shape == (n, 12, 2)
            assert batch["past"].dtype == batch["future"].dtype == torch.float32
            assert torch.all(batch["past"][:, -1] == 0)
            count += n
        assert count == report["splits"][name]["examples"]
