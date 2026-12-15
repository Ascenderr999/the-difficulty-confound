"""Plot the nested held-out error reductions at all checkpoints."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    with (folder / "strict.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["omit_width"] == "none"]
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 5.8), sharey=True)
    fig.subplots_adjust(left=.14, right=.96, top=.78, bottom=.20, wspace=.15)
    fig.suptitle("When does knowing the direction of the gap help?", fontsize=17,
                 x=.035, ha="left", y=.97, weight="bold", color="#102a43")
    fig.text(.035, .87, "Relative reduction in held-out mean squared error (%)    /    Higher is better",
             color="#405970", fontsize=11)
    y = np.array([0, 1, 2, 3.6, 4.6, 5.6, 7.2, 8.2, 9.2, 10.2])
    for ax, title, key, low, high, color in zip(
            axs, ["Magnitude and direction vs pooled", "Direction added after magnitude"],
            ["both_vs_pooled_pct", "gain_over_absolute_pct"], ["both_lo", "lo"], ["both_hi", "hi"],
            ["#006d77", "#b04c22"]):
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=10)
        ax.axvline(0, color="#637789", lw=1)
        ax.hlines(y, [float(r[low]) for r in rows], [float(r[high]) for r in rows], color=color, lw=2)
        ax.scatter([float(r[key]) for r in rows], y, s=36, color=color, zorder=3)
        ax.set_yticks(y, [r["dataset"]+"   "+r["step"] for r in rows])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="x", alpha=.15)
        for pos in (2.8, 6.4):
            ax.axhline(pos, color="#dce4ec")
    axs[0].invert_yaxis()
    fig.text(.035, .065, "Eight held-out seeds per checkpoint. Inner labels also held out by answer modulo 5.\n"
             "Bars show descriptive 95% paired bootstrap intervals over fixed fold losses (20,000 draws).",
             fontsize=9, color="#405970")
    fig.savefig(folder / "transfer.png", dpi=175)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
