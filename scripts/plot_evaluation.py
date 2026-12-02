"""Static evaluation figures: training curves and qualitative test examples.

    python scripts/plot_evaluation.py --curves GRU=runs/gru/history.csv Transformer=runs/tf/history.csv
    python scripts/plot_evaluation.py --examples runs/examples.json --out-dir figures

The script only draws what it is given: every number comes from the input files.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]  # Okabe-Ito
MARKERS = ["o", "^", "D", "v", "P", "X"]
MODEL_STYLES = {"CV": ("#697b88", "o"), "GRU": ("#D55E00", "^"), "Transformer": ("#0072B2", "D")}
OBSERVED, TRUTH = "#555555", "#000000"
CURVE_COLUMNS = ("epoch", "train_ade", "val_ade")
EXAMPLE_KEYS = ("label", "scene", "category", "instance", "sample", "past_m", "future_m",
                "predictions_m", "ade_m", "fde_m", "model")
MIN_SPAN_M = 4.0  # smallest panel width, so a near-stationary agent is still readable

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#DDDDDD",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def style(name, index):
    return MODEL_STYLES.get(name, (PALETTE[index % len(PALETTE)], MARKERS[index % len(MARKERS)]))


def finite(value, what):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} is not finite: {value!r}")
    return number


def read_history(path):
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in CURVE_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing column(s) {', '.join(missing)}")
        rows = [[finite(row[c], f"{path}: {c}") for c in CURVE_COLUMNS] for row in reader]
    if not rows:
        raise ValueError(f"{path}: no epochs")
    rows.sort()
    return tuple(zip(*rows))


def plot_curves(specs, out_dir):
    histories = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"--curves expects NAME=path/to/history.csv, got {spec!r}")
        if name in histories:
            raise ValueError(f"--curves: duplicate model name {name!r}")
        histories[name] = read_history(path)

    fig, ax = plt.subplots(figsize=(5.6, 2.75))
    model_handles = []
    for index, (name, (epochs, train, val)) in enumerate(histories.items()):
        colour, _ = style(name, index)
        model_handles.append(Line2D([], [], color=colour, lw=2.0, label=name))
        best = min(range(len(val)), key=val.__getitem__)
        ax.plot(epochs, train, color=colour, lw=1.3, ls="--", label=f"{name} train")
        ax.plot(epochs, val, color=colour, lw=1.6, label=f"{name} validation")
        ax.plot(epochs[best], val[best], ls="none", marker="*", ms=11, color=colour,
                mec="black", mew=0.7, zorder=5,
                label=f"{name} min. validation: {val[best]:.3f} m (epoch {epochs[best]:g})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ADE (m)")
    ax.set_title("Learning curves at the selected learning rates")
    ax.xaxis.get_major_locator().set_params(integer=True)
    stage_handles = [
        Line2D([], [], color="#333333", ls="--", label="Train"),
        Line2D([], [], color="#333333", ls="-", label="Validation"),
        Line2D([], [], color="#333333", ls="none", marker="*", ms=8, label="Best validation"),
    ]
    ax.legend(handles=model_handles + stage_handles, loc="upper right", ncol=2)
    return save(fig, out_dir, "training_curve.png")


def points(value, what, minimum=1):
    pts = [(finite(p[0], what), finite(p[1], what)) for p in value]
    if len(pts) < minimum or any(len(p) != 2 for p in value):
        raise ValueError(f"{what}: expected at least {minimum} [x, y] point(s)")
    return pts


def load_examples(path):
    with open(path) as handle:
        examples = json.load(handle)
    if not isinstance(examples, list) or len(examples) != 2:
        raise ValueError(f"{path}: expected an array of exactly 2 examples")
    for i, example in enumerate(examples):
        missing = [k for k in EXAMPLE_KEYS if k not in example]
        if missing:
            raise ValueError(f"{path}: example {i} missing {', '.join(missing)}")
        example["past_m"] = points(example["past_m"], f"example {i} past_m")
        example["future_m"] = points(example["future_m"], f"example {i} future_m")
        if not isinstance(example["predictions_m"], dict) or not example["predictions_m"]:
            raise ValueError(f"{path}: example {i} predictions_m must map model name to points")
        example["predictions_m"] = {name: points(pred, f"example {i} prediction {name}")
                                    for name, pred in example["predictions_m"].items()}
        if example["model"] not in example["predictions_m"]:
            raise ValueError(f"{path}: example {i} model {example['model']!r} has no prediction")
        for key in ("ade_m", "fde_m"):
            example[key] = finite(example[key], f"example {i} {key}")
    return examples


def plot_examples(path, out_dir):
    examples = load_examples(path)
    names = list(dict.fromkeys(n for e in examples for n in e["predictions_m"]))
    styles = {name: style(name, i) for i, name in enumerate(names)}

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 4.3))
    for ax, example in zip(axes, examples):
        past, future = example["past_m"], example["future_m"]
        now = past[-1]  # histories are chronological and end at the current position
        everything = past + future
        ax.plot(*zip(*past), color=OBSERVED, lw=1.6, marker="o", ms=3.5, zorder=3)
        ax.plot(*zip(now, *future), color=TRUTH, lw=2.0, marker="o", ms=3, zorder=4)
        ax.plot(*future[-1], ls="none", marker="s", ms=7, mfc="white", mec=TRUTH, mew=1.5, zorder=6)
        for name, pred in example["predictions_m"].items():
            colour, marker = styles[name]
            chosen = name == example["model"]
            ax.plot(*zip(now, *pred), color=colour, lw=2.0 if chosen else 1.3,
                    ls="-" if chosen else "--", zorder=5)
            ax.plot(*pred[-1], ls="none", marker=marker, ms=6.5, color=colour,
                    mec="white", mew=0.6, zorder=7)
            everything = everything + pred
        ax.plot(*now, ls="none", marker="*", ms=14, mfc="#F0E442", mec="black", mew=0.9, zorder=8)

        xs, ys = zip(*everything)
        half = 0.5 * max(max(xs) - min(xs), max(ys) - min(ys), MIN_SPAN_M) * 1.15
        cx, cy = 0.5 * (max(xs) + min(xs)), 0.5 * (max(ys) + min(ys))
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        category = example["category"].removeprefix("vehicle.").replace("bus.rigid", "rigid bus")
        ax.set_title(f"{example['label']} · {category} · {example['scene']}\n"
                     f"{example['model']} ADE {example['ade_m']:.2f} m  |  FDE {example['fde_m']:.2f} m")

    handles = [
        Line2D([], [], color=OBSERVED, lw=1.6, marker="o", ms=3.5, label="Observed history"),
        Line2D([], [], ls="none", marker="*", ms=12, mfc="#F0E442", mec="black", label="Current position"),
        Line2D([], [], color=TRUTH, lw=2.0, marker="s", ms=6, mfc="white", mec=TRUTH, mew=1.5,
               label="Annotated future"),
    ] + [Line2D([], [], color=c, lw=1.6, marker=m, ms=6, label=name, ls="-" if name == examples[0]["model"] else "--")
         for name, (c, m) in styles.items()]
    fig.legend(handles=handles, loc="lower center", ncol=min(3, len(handles)),
               bbox_to_anchor=(0.5, 0.025))
    fig.subplots_adjust(bottom=0.24, top=0.85, wspace=0.31)
    return save(fig, out_dir, "test_examples.png")


def save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / name
    fig.savefig(target)
    plt.close(fig)
    print(f"wrote {target}")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--curves", nargs="+", metavar="NAME=CSV",
                        help="per-model history CSVs with columns epoch,train_ade,val_ade (metres)")
    parser.add_argument("--examples", type=Path, metavar="JSON",
                        help="JSON array of exactly 2 test examples")
    parser.add_argument("--out-dir", type=Path, default=Path("figures"),
                        help="directory for the PNGs (default: figures)")
    args = parser.parse_args(argv)
    if not args.curves and not args.examples:
        parser.error("nothing to plot: pass --curves and/or --examples")
    try:
        if args.curves:
            plot_curves(args.curves, args.out_dir)
        if args.examples:
            plot_examples(args.examples, args.out_dir)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
