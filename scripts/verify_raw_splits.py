"""Compare saved nuScenes mini splits with a fresh extraction from raw annotations.

Usage: python scripts/verify_raw_splits.py DATA_ROOT [SPLITS_PKL]
DATA_ROOT must contain v1.0-mini/ and maps/prediction/prediction_scenes.json.
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from nuscenes import NuScenes
from nuscenes.eval.prediction.splits import get_prediction_challenge_split
from nuscenes.prediction import PredictHelper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import build_splits  # noqa: E402


def by_token(examples):
    indexed = {(ex["instance"], ex["sample"]): ex for ex in examples}
    if len(indexed) != len(examples):
        raise ValueError("Duplicate instance/sample pair in a split")
    return indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("splits_pkl", nargs="?", type=Path,
                        default=Path("data/processed/splits.pkl"))
    args = parser.parse_args()

    nusc = NuScenes(version="v1.0-mini", dataroot=str(args.data_root), verbose=False)
    helper = PredictHelper(nusc)
    mini_train = get_prediction_challenge_split("mini_train", dataroot=str(args.data_root))
    mini_val = get_prediction_challenge_split("mini_val", dataroot=str(args.data_root))
    fresh = dict(zip(("train", "val", "test"),
                     build_splits(nusc, helper, mini_train, mini_val)))
    with args.splits_pkl.open("rb") as handle:
        saved = pickle.load(handle)

    errors = []
    for split in ("train", "val", "test"):
        actual = by_token(saved[split])
        expected = by_token(fresh[split])
        missing = expected.keys() - actual.keys()
        extra = actual.keys() - expected.keys()
        if missing or extra:
            errors.append(f"{split}: missing={len(missing)}, extra={len(extra)}")
        max_difference = 0.0
        for token in expected.keys() & actual.keys():
            left, right = actual[token], expected[token]
            for field in ("scene", "category"):
                if left[field] != right[field]:
                    errors.append(f"{split} {token}: {field} differs")
            for field in ("past", "mask", "future"):
                a, b = np.asarray(left[field]), np.asarray(right[field])
                if a.shape != b.shape:
                    errors.append(f"{split} {token}: {field} shape differs")
                    continue
                difference = float(np.max(np.abs(a - b)))
                max_difference = max(max_difference, difference)
                if not np.allclose(a, b, rtol=0, atol=1e-5):
                    errors.append(f"{split} {token}: {field} differs (max {difference:.6g} m)")
        order_matches = list(actual) == list(expected)
        print(f"{split}: saved={len(actual)}, fresh={len(expected)}, "
              f"order_matches={order_matches}, max_coordinate_difference={max_difference:.6g} m")

    if errors:
        for error in errors[:20]:
            print(error, file=sys.stderr)
        print(f"FAIL: {len(errors)} discrepancies", file=sys.stderr)
        return 1
    print("PASS: all split assignments, metadata, masks, and coordinates match raw nuScenes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
