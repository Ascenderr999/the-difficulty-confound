"""Figures for Experiment 31 (grid on in every axis). Usage: python3 figures.py E1DIR E2SUMMARY_JSON OUTDIR"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import irt_core as ic
from e1_checkpoints import DS


def e2_power(e2json, out):
    cells = {c["cell"]: c for c in json.load(open(e2json))}
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, g in zip(axs, ("G4a", "G2a", "G3a")):
        for n, mk in zip((20, 40, 80, 160), "osd^"):
            xs, ys, es = [], [], []
            null = cells.get(f"null_n{n}_equal_sd1.5_s0.5")
            if null and g in null:
                xs.append(0.0); ys.append(null[g]["rate"]); es.append(null[g]["se"])
            for gm in (0.5, 1.0, 2.0):
                c = cells.get(f"ref_g{gm}_n{n}_equal_sd1.5_s0.5")
                if c and g in c and c["reps"] >= 25:
                    xs.append(gm); ys.append(c[g]["rate"]); es.append(c[g]["se"])
            if xs:
                ax.errorbar(xs, ys, yerr=es, marker=mk, label=f"n = {n}", capsize=2)
        ax.axhline(0.8, ls=":", c="gray"); ax.axhline(0.05, ls=":", c="gray")
        ax.set_xlabel("gamma (exposure effect, logits per unit z)"); ax.set_title(f"{g} pass rate")
        ax.grid(True)
    axs[0].set_ylabel("share of replicates passing"); axs[0].legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_e2_power.png"), dpi=130); plt.close(fig)


def e1_scatter(e1dir, out):
    fig, axs = plt.subplots(2, 3, figsize=(13, 8))
    for k, (dsn, d) in enumerate(DS.items()):
        M1 = np.load(os.path.join(e1dir, "matrices", f"{dsn}_m{d['mix'][0]}_c{d['primary']}.npz"))
        M2 = np.load(os.path.join(e1dir, "matrices", f"{dsn}_m{d['mix'][4]}_c{d['primary']}.npz"))
        st = M1["strata"]
        a1, a2 = M1["Y"].mean(0), M2["Y"].mean(0)
        ax = axs[0, k]
        for s, col in ((0, "tab:blue"), (1, "tab:orange")):
            ax.scatter(a1[st == s], a2[st == s], s=5, alpha=0.5, c=col, label=f"stratum {s}")
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set_xlabel(f"item accuracy, group {d['mix'][0]}"); ax.set_ylabel(f"item accuracy, group {d['mix'][4]}")
        ax.set_title(f"{dsn}, checkpoint {d['primary']}"); ax.grid(True); ax.legend(markerscale=3)
        f1, f2 = ic.fit_1pl(M1["Y"]), ic.fit_1pl(M2["Y"])
        ax = axs[1, k]
        for s, col in ((0, "tab:blue"), (1, "tab:orange")):
            ax.scatter(f1["b"][st == s], f2["b"][st == s], s=5, alpha=0.5, c=col)
        lim = [min(f1["b"].min(), f2["b"].min()), max(f1["b"].max(), f2["b"].max())]
        ax.plot(lim, lim, "k:", lw=1)
        ax.set_xlabel(f"Rasch b, group {d['mix'][0]} (all 8 seeds)"); ax.set_ylabel(f"Rasch b, group {d['mix'][4]}"); ax.grid(True)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_e1_scatter.png"), dpi=130); plt.close(fig)


def e1_gap(e1dir, out):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (dsn, d) in zip(axs, DS.items()):
        p = os.path.join(e1dir, "results", f"{dsn}_c{d['primary']}_g0-4.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        gaps = r["G4"]["G4a"]["per_block_ce_gap"]
        ax.bar(range(1, 9), gaps, color="tab:gray")
        est = r["G4"]["G4a"]["ce_gap_other_minus_same"]
        ax.axhline(est["est"], c="k"); ax.axhspan(est["lo"], est["hi"], color="tab:blue", alpha=0.15)
        ax.axhline(0.05, ls=":", c="r")
        ax.set_xlabel("test seed block"); ax.set_ylabel("CE(other) - CE(same), nats"); ax.set_title(f"{dsn} {d['mix'][0]} vs {d['mix'][4]}")
        ax.grid(True)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_e1_ce_gap.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    e1, e2, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    if os.path.exists(e2):
        e2_power(e2, out)
    e1_scatter(e1, out)
    e1_gap(e1, out)
