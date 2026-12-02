"""Regenerate the architecture and training-data figures for the paper."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

from trajectory_forecasting.validation import load_splits


FIGURES = Path(__file__).resolve().parent / "figures"
INK = "#1d3247"
BLUE = "#356585"
GREEN = "#226c66"
plt.rcParams.update({"font.size": 8.5, "axes.labelcolor": INK, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def architecture():
    fig, ax = plt.subplots(figsize=(5.5, 2.76))
    fig.subplots_adjust(left=.008, right=.992, bottom=.015, top=.985)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def block(x, y, width, height, title, details, fill, edge):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                     boxstyle="round,pad=0.005,rounding_size=0.018",
                     linewidth=.9, facecolor=fill, edgecolor=edge))
        ax.text(x+width/2, y+height*.72, title, ha="center", va="center",
                fontsize=8.9, fontweight="bold", color=edge)
        ax.text(x+width/2, y+height*.33, details, ha="center", va="center",
                fontsize=7.7, linespacing=1.15)

    def branch(top, lower, branch_y, split):
        xs = (.263, .737)
        for x in xs:
            if split:
                ax.plot([.5, .5, x], [top, branch_y, branch_y], color=INK, lw=.8)
                ax.annotate("", (x, lower), (x, branch_y+.004),
                            arrowprops={"arrowstyle": "-|>", "color": INK, "lw": .8,
                                        "shrinkA": 0, "shrinkB": 0, "mutation_scale": 8})
            else:
                ax.plot([x, x, .5], [top, branch_y, branch_y], color=INK, lw=.8)
        if not split:
            ax.annotate("", (.5, lower), (.5, branch_y+.004),
                        arrowprops={"arrowstyle": "-|>", "color": INK, "lw": .8,
                                    "shrinkA": 0, "shrinkB": 0, "mutation_scale": 8})

    block(.105,.785,.79,.20, "Observed positions and validity mask",
          "5 × 2 local coordinates ÷ 10 m  →  linear 2 to 64\n+ fixed sinusoidal encoding at the original time indices",
          "#f1f4f7", INK)
    branch(.779,.679,.727,True)
    block(.032,.37,.46,.30,"GRU",
          "Pack valid slots, oldest to newest\nOne recurrent layer, 64 hidden units\nRead the last valid hidden state",
          "#ecf3f8", BLUE)
    block(.508,.37,.46,.30,"Temporal Transformer",
          "Mask padded keys in two encoder blocks\n4 heads, 128-unit feed-forward layers\nRead the current slot",
          "#e9f4f1", GREEN)
    branch(.364,.255,.31,False)
    block(.105,.022,.79,.225,"Direct trajectory head",
          "Linear 64 to 64  →  ReLU  →  dropout (0.1)  →  linear 64 to 24\nReshape as 12 × 2 and multiply by 10 m",
          "#f1f4f7", INK)
    fig.savefig(FIGURES / "architecture.png", dpi=325, facecolor="white")
    plt.close(fig)


def training_data(train):
    # Stable token order makes the illustrated windows independent of list ordering.
    ordered = sorted(train, key=lambda example: (example["instance"], example["sample"]))
    sample_size = min(40, len(ordered))
    chosen = np.random.default_rng(0).choice(len(ordered), size=sample_size, replace=False)
    endpoints = np.stack([example["future"][-1] for example in ordered])
    lengths = np.array([int(example["mask"].sum()) for example in ordered])

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.74),
                             gridspec_kw={"width_ratios": [1.2, 1.25, 1.0]})
    fig.subplots_adjust(left=.086, right=.99, bottom=.285, top=.885, wspace=.48)
    full, close, hist = axes
    future_color = "#bc6428"
    for ax in (full, close):
        dots = ax.scatter(*endpoints.T, s=4, color="#929da5", alpha=.55,
                          linewidths=0, zorder=2)
        for index in chosen:
            example = ordered[index]
            past = example["past"][example["mask"].astype(bool)]
            future = np.vstack((past[-1], example["future"]))
            past_line, = ax.plot(*past.T, color=BLUE, alpha=.7, lw=.65, zorder=3)
            future_line, = ax.plot(*future.T, color=future_color, alpha=.60,
                                   lw=.62, zorder=3)
        ax.scatter(0, 0, s=18, marker="+", linewidths=1.1, color=INK, zorder=5)
        ax.axvline(0, lw=.55, ls=":", color=INK, zorder=1)
        ax.set_aspect("equal", adjustable="box", anchor="N")
        ax.set_xlabel("Lateral x (m)", fontsize=8)

    # Keep the whole trajectory in the overview. The second panel magnifies
    # both spatial axes equally, so turning angles retain their physical meaning.
    full.set(xlim=(-64, 64), ylim=(-40, 115), xticks=[-50, 0, 50],
             yticks=[-30, 0, 30, 60, 90])
    full.set_ylabel("Forward y (m)", fontsize=8)
    full.set_title("Full paths", fontsize=8.7, fontweight="bold")
    close.set(xlim=(-14, 14), ylim=(-6, 22), xticks=[-10, 0, 10],
              yticks=[0, 10, 20])
    close.set_title("Near the origin", fontsize=8.7, fontweight="bold")
    full.add_patch(Rectangle((-14, -6), 28, 28, fill=False, ls="--", lw=.62,
                             edgecolor=INK, zorder=4))

    steps = np.arange(2, 6)
    counts = [np.count_nonzero(lengths == n) for n in steps]
    bars = hist.bar(steps, counts, width=.65, color=GREEN, zorder=3)
    hist.bar_label(bars, padding=2, fontsize=7.5)
    hist.set_xticks(steps)
    hist.set_ylim(0, max(counts)*1.15)
    hist.set_yticks([0, 250, 500])
    hist.set_xlabel("Positions in history", fontsize=8)
    hist.set_ylabel("Windows", fontsize=8, labelpad=2)
    hist.set_title("Observed history", fontsize=8.7, fontweight="bold")

    for ax in axes:
        ax.yaxis.grid(True, color="#dce2e6", linewidth=.45, zorder=0)
        ax.tick_params(labelsize=7.4, length=2, width=.6, pad=2)
        ax.spines["bottom"].set_color("#849097")
        ax.spines["left"].set_color("#849097")
    fig.legend([past_line, future_line, dots],
               [f"Observed past ({len(chosen)})", f"Annotated future ({len(chosen)})",
                f"All endpoints ({len(ordered)})"],
               loc="lower center", bbox_to_anchor=(.5, .005), ncol=3, fontsize=7.8,
               frameon=False, handlelength=1.7, columnspacing=1.6)
    fig.savefig(FIGURES / "training_data.png", dpi=325, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", type=Path)
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    architecture()
    training_data(load_splits(args.splits)["train"])
