"""Render the terminal-checkpoint counts and D3 item 100295 trajectory."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit import TERMINAL, UPSTREAM


def plot(repo, results, output):
    summary = json.loads((results / "summary.json").read_text())
    terminal = [r for r in summary if r["checkpoint"] == TERMINAL[r["dataset"]]]
    labels = [f"{r['dataset']}\n{r['n_items']:,} items" for r in terminal]
    rest = [r["mh"]["rest_holm"] for r in terminal]
    paired = [r["paired"]["max_statistic"] for r in terminal]
    palette = ["#226c8b", "#bd5935"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 4.4), layout="constrained")
    positions = np.arange(len(labels))
    for offset, values, label, color in zip((-0.18, 0.18), (rest, paired),
                                            ("Rest-score MH + Holm", "Paired max-statistic"),
                                            palette):
        bars = left.bar(positions + offset, values, width=0.33, label=label, color=color)
        left.bar_label(bars, padding=3)
    left.set_xticks(positions, labels)
    left.set_ylim(0, 485)
    left.set_ylabel("Held-out items flagged at 0.05")
    left.set_title("Terminal checkpoint · 0.10 vs 0.90 histories")
    left.legend(frameon=False)
    stages = [0, 100, 300, 1000]
    matrix_dir = repo / "experiments" / UPSTREAM / "data" / "matrices"
    for mix, color in zip(("0.10", "0.90"), palette):
        correct = []
        for step in stages:
            with np.load(matrix_dir / f"D3_m{mix}_c{step}.npz", allow_pickle=False) as m:
                j = np.flatnonzero(m["item_id"] == 100295).item()
                correct.append(int(m["Y"][:, j].sum()))
        right.plot(stages, correct, "o-", label=f"Pretraining share {mix}", color=color)
        for x, y in zip(stages, correct):
            right.annotate(f"{y}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center")
    right.set_xticks(stages)
    right.set_ylim(0, 42)
    right.set_xlabel("Balanced adaptation updates")
    right.set_ylabel("Correct models out of 40 per history")
    right.set_title("D3 held-out item 100295 · descriptive trace")
    right.legend(frameon=False, loc="lower right")
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", alpha=0.24)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=180)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(a.repo, a.results, a.output)
