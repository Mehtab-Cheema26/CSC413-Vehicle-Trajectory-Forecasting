"""Build trajectory splits and timestamp-derived CV speeds from nuScenes v1.0-mini.

Usage: python scripts/prepare_splits.py DATA_ROOT [OUTPUT_DIR]
DATA_ROOT contains the extracted v1.0-mini tables, the four maps/*.png files,
and maps/prediction/prediction_scenes.json from map expansion v1.3.
Run in a Python environment with nuscenes-devkit, NumPy and PyTorch.
"""

import argparse
import json
import math
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

from nuscenes import NuScenes
from nuscenes.eval.prediction.splits import get_prediction_challenge_split
from nuscenes.prediction import PredictHelper

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from data import build_splits
from trajectory_forecasting.models.constant_velocity import speeds_from_helper
from trajectory_forecasting.validation import audit_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output_dir", type=Path, nargs="?", default=Path("data/processed"))
    args = parser.parse_args()

    root = str(args.data_root)
    nusc = NuScenes(version="v1.0-mini", dataroot=root, verbose=False)
    helper = PredictHelper(nusc)
    mini_train = get_prediction_challenge_split("mini_train", dataroot=root)
    mini_val = get_prediction_challenge_split("mini_val", dataroot=root)
    splits = dict(zip(("train", "val", "test"), build_splits(nusc, helper, mini_train, mini_val)))
    audit = audit_splits(splits)
    if not audit["passed"]:
        raise ValueError("Invalid extracted splits: " + ", ".join(audit["errors"]))

    speeds = {}
    for examples in splits.values():
        for ex, speed in zip(examples, speeds_from_helper(helper, examples).tolist(), strict=True):
            if math.isinf(speed) or speed < 0:
                raise ValueError(f"Invalid devkit speed: {speed}")
            key = f"{ex['instance']}_{ex['sample']}"
            speeds[key] = None if math.isnan(speed) else speed

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as tmp:
        directory = Path(tmp)
        # Protocol 4 uses the ndarray constructors accepted by the project's restricted loader.
        (directory / "splits.pkl").write_bytes(pickle.dumps(splits, protocol=4))
        (directory / "speeds.json").write_text(json.dumps(speeds, sort_keys=True, allow_nan=False) + "\n")
        for name in ("splits.pkl", "speeds.json"):
            (directory / name).replace(args.output_dir / name)
    print(", ".join(f"{role}={len(examples)}" for role, examples in splits.items()))
    print(f"Wrote {len(speeds)} timestamp-derived speeds to {args.output_dir} (missing values are null).")


if __name__ == "__main__":
    main()
