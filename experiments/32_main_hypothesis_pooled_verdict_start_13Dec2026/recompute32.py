#!/usr/bin/env python3
"""Exp 32: independent recompute of the frozen ranking-reversal gates (archive 03, 04, 05, 06) from the
committed per-seed, per-width tables, plus an exploratory width trend. Plain Python + numpy; does not
import any repo analysis code. Seed-block percentile bootstrap (complete seeds resampled, widths
averaged within seed), 20,000 draws, rng seed 20261213."""
import csv, json, math, sys, pathlib
import numpy as np

ROOT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(".")
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("results")
OUT.mkdir(parents=True, exist_ok=True)
A = ROOT / "experiments" / "archive"
STUDIES = {
    "03": ("03_answer_matched_alignment", ["e_low", "e_high"]),
    "04": ("04_monotone_ridge_heldout_addition", ["e_low", "e_high"]),
    "06": ("06_compositional_carry_marginal_matched", ["e_low", "e_high", "pure_single_vs_double_low", "pure_double_vs_single_high"]),
    "05": ("05_pretraining_history_and_retention", None),
}
B = 20000
rng = np.random.default_rng(20261213)

def load(folder):
    rows = list(csv.DictReader(open(A / folder / "expt_v1/results/intervention_seed_width.csv")))
    return rows

def boot_mean(mat):  # mat: seeds x widths -> CI of mean over widths then seeds
    per_seed = mat.mean(axis=1)
    n = len(per_seed)
    idx = rng.integers(0, n, size=(B, n))
    bs = per_seed[idx].mean(axis=1)
    return float(per_seed.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def boot_slope(mat, widths):  # OLS slope of seed-mean-by-width on log2 width, seed-block bootstrap
    x = np.log2(np.array(widths, float)); x = x - x.mean()
    def slope(m):
        y = m.mean(axis=0)
        return float((x * (y - y.mean())).sum() / (x * x).sum())
    n = mat.shape[0]
    idx = rng.integers(0, n, size=(B, n))
    bs = np.array([slope(mat[i]) for i in idx[:4000]])  # 4,000 draws for the slope (CPU budget)
    return slope(mat), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

out = {"bootstrap": "seed-block percentile, 20000 draws (slope: 4000), rng 20261213", "studies": {}}
for key, (folder, cols) in STUDIES.items():
    rows = load(folder)
    if cols is None:
        cols = [c for c in rows[0].keys() if c not in ("seed", "width")]
    seeds = sorted({r["seed"] for r in rows}, key=int); widths = sorted({int(r["width"]) for r in rows})
    res = {"folder": folder, "seeds": len(seeds), "widths": widths, "stats": {}}
    for c in cols:
        try:
            mat = np.array([[float(next(r[c] for r in rows if r["seed"] == s and int(r["width"]) == w)) for w in widths] for s in seeds])
        except (ValueError, StopIteration):
            if STUDIES[key][1] is not None:
                raise SystemExit(f"missing or bad cell for {key} {c}")
            continue
        est, lo, hi = boot_mean(mat)
        byw = {str(w): float(mat[:, j].mean()) for j, w in enumerate(widths)}
        pos_cells = int((mat > 0).sum())
        sl = boot_slope(mat, widths)
        res["stats"][c] = {"estimate": est, "lo": lo, "hi": hi, "by_width": byw,
                           "cells_positive": pos_cells, "cells_total": int(mat.size),
                           "widths_positive_mean": int(sum(v > 0 for v in byw.values())),
                           "slope_per_doubling": {"estimate": sl[0], "lo": sl[1], "hi": sl[2]},
                           "largest_width_mean": byw[str(max(widths))]}
    out["studies"][key] = res

json.dump(out, open(OUT / "recompute32.json", "w"), indent=2)
for k, r in out["studies"].items():
    print(f"== {k} {r['folder']} seeds={r['seeds']} widths={r['widths']}")
    for c, s in r["stats"].items():
        print(f"  {c:28s} {100*s['estimate']:7.2f} [{100*s['lo']:6.2f}, {100*s['hi']:6.2f}] pos cells {s['cells_positive']}/{s['cells_total']}"
              f" | by width " + " ".join(f"{w}:{100*v:.1f}" for w, v in s['by_width'].items())
              + f" | slope/doubling {100*s['slope_per_doubling']['estimate']:.2f} [{100*s['slope_per_doubling']['lo']:.2f}, {100*s['slope_per_doubling']['hi']:.2f}]")
