"""Audit the supplied artifact without implementing or altering preprocessing."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from numpy._core.multiarray import _reconstruct

EXPECTED_SCENES = {
    "val": {"scene-0757", "scene-0061"},
    "test": {"scene-0103", "scene-0916"},
}
# The proposal names the validation/test scenes but does not enumerate training scenes.
EXPECTED_COUNTS = {"train": 646, "val": 96, "test": 61}
VEHICLES = {"vehicle.car", "vehicle.bus.rigid", "vehicle.truck"}


class ArrayOnlyUnpickler(pickle.Unpickler):
    """Restrict globals to the NumPy constructors present in the supplied pickle."""

    def find_class(self, module, name):
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
            ("numpy._core.multiarray", "_reconstruct"): _reconstruct,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unsupported pickle global: {module}.{name}")
        return allowed[module, name]


def load_splits(path: str | Path) -> dict:
    with Path(path).open("rb") as handle:
        return ArrayOnlyUnpickler(handle).load()


def audit_splits(splits: dict, *, check_proposal: bool = True) -> dict:
    errors = []
    summaries = {}
    scenes_by_split = {}
    instances_by_split = {}
    tokens_by_split = {}
    if not isinstance(splits, dict) or set(splits) != {"train", "val", "test"}:
        return {"passed": False, "errors": ["Expected train/val/test dictionary"], "splits": {}}
    for split, examples in splits.items():
        if not isinstance(examples, list) or not examples:
            errors.append(f"{split}: expected a nonempty list of examples")
            continue
        scenes, categories, histories = Counter(), Counter(), Counter()
        instances, tokens = set(), set()
        for index, ex in enumerate(examples):
            label = f"{split}[{index}]"
            required = {"past", "mask", "future", "scene", "category", "instance", "sample"}
            if not isinstance(ex, dict) or not required <= ex.keys():
                errors.append(f"{label}: missing required example fields")
                continue
            if not all(isinstance(ex[key], str) and ex[key] for key in required - {"past", "mask", "future"}):
                errors.append(f"{label}: metadata must contain nonempty strings")
                continue
            arrays_ok = True
            for key, shape in (("past", (5, 2)), ("mask", (5,)), ("future", (12, 2))):
                arr = ex[key]
                if not isinstance(arr, np.ndarray) or arr.shape != shape or arr.dtype != np.float32:
                    errors.append(f"{label}: {key} must be float32 {shape}")
                    arrays_ok = False
                elif not np.isfinite(arr).all():
                    errors.append(f"{label}: {key} contains nonfinite values")
                    arrays_ok = False
            if arrays_ok:
                mask = ex["mask"]
                if not np.isin(mask, [0, 1]).all() or mask[-1] != 1 or (np.diff(mask) < 0).any():
                    errors.append(f"{label}: mask must be binary left padding with current valid")
                if not np.all(ex["past"][-1] == 0):
                    errors.append(f"{label}: current position is not the origin")
                if not np.all(ex["past"][mask == 0] == 0):
                    errors.append(f"{label}: padded positions are not zero")
                histories[str(int(mask.sum()))] += 1
            if ex["category"] not in VEHICLES:
                errors.append(f"{label}: unexpected target category {ex['category']}")
            token = (ex["instance"], ex["sample"])
            if token in tokens:
                errors.append(f"{label}: duplicate instance/sample example")
            tokens.add(token)
            instances.add(ex["instance"])
            scenes[ex["scene"]] += 1
            categories[ex["category"]] += 1
        summaries[split] = {
            "examples": len(examples), "scenes": dict(sorted(scenes.items())),
            "categories": dict(sorted(categories.items())),
            "valid_observation_counts_including_current": dict(sorted(histories.items())),
            "unique_instances": len(instances),
        }
        scenes_by_split[split], instances_by_split[split], tokens_by_split[split] = set(scenes), instances, tokens
        if check_proposal:
            if len(examples) != EXPECTED_COUNTS[split]:
                errors.append(f"{split}: count differs from proposal ({EXPECTED_COUNTS[split]})")
            if split in EXPECTED_SCENES and set(scenes) != EXPECTED_SCENES[split]:
                errors.append(f"{split}: scene identities differ from proposal")
            if split == "train" and len(scenes) != 6:
                errors.append("train: proposal requires six training scenes")
    for i, left in enumerate(scenes_by_split):
        for right in list(scenes_by_split)[i + 1:]:
            for label, groups in (("scenes", scenes_by_split), ("instances", instances_by_split), ("tokens", tokens_by_split)):
                overlap = groups[left] & groups[right]
                if overlap:
                    errors.append(f"{left}/{right}: {len(overlap)} shared {label}")
    return {
        "passed": not errors, "errors": errors, "splits": summaries,
        "checks": ["float32 shapes and finiteness", "left-padded binary masks", "current origin",
                   "zero padding", "vehicle target categories", "duplicate tokens",
                   "disjoint scene/instance/token splits", "proposal split counts and held-out scenes"],
        "limitations": [
            "Artifact checks cannot independently establish global-to-agent rotation or physical units.",
            "No raw timestamps/speed metadata are available for exact CV forecasts.",
            "Dataset transforms are checked separately against the unchanged TrajectoryDataset wrapper.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_splits(load_splits(args.path))
    report["artifact"] = {"name": args.path.name, "bytes": args.path.stat().st_size,
                          "sha256": hashlib.sha256(args.path.read_bytes()).hexdigest()}
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
