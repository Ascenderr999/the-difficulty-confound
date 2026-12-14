#!/usr/bin/env python3
"""Exp 32 part B (exploratory, not a frozen gate): does the training-history reversal survive in
log-loss (mean bits per answer) at the largest width, where accuracy saturates near 100%?
Reads the committed per-seed test_metrics.csv of archive 03, 04, 06. At the final step, for the
lowest and highest mixture q: accuracy lead = acc(common stratum) - acc(rare stratum); bits lead =
bits(rare) - bits(common). Positive at BOTH mixtures = the harder stratum flips with training history.
Seed-block percentile bootstrap, 20,000 draws, rng 20261214."""
import csv, json, sys, pathlib
import numpy as np
ROOT = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261214); B = 20000
res = {}
for folder in ["03_answer_matched_alignment", "04_monotone_ridge_heldout_addition", "06_compositional_carry_marginal_matched"]:
    rows = list(csv.DictReader(open(ROOT / "experiments/archive" / folder / "expt_v1/results/test_metrics.csv")))
    step = max(int(r["steps"]) for r in rows)
    rows = [r for r in rows if int(r["steps"]) == step]
    qs = sorted({float(r["mixture"]) for r in rows}); qlo, qhi = qs[0], qs[-1]
    seeds = sorted({r["seed"] for r in rows}, key=int); widths = sorted({int(r["width"]) for r in rows})
    def lead(seed, w, q, metric):
        cell = [r for r in rows if r["seed"] == seed and int(r["width"]) == w and float(r["mixture"]) == q]
        assert len(cell) == 2, (folder, seed, w, q, len(cell))
        common, rare = sorted(cell, key=lambda r: -float(r["stratum_fraction"]))
        assert float(common["stratum_fraction"]) > float(rare["stratum_fraction"]), (folder, seed, w, q)
        if metric == "acc":
            return int(common["correct"]) / int(common["n"]) - int(rare["correct"]) / int(rare["n"])
        return float(rare["mean_bits"]) - float(common["mean_bits"])
    out = {"step": step, "q_low": qlo, "q_high": qhi, "widths": widths, "seeds": len(seeds)}
    for metric in ["acc", "bits"]:
        for q, name in [(qlo, "low"), (qhi, "high")]:
            mat = np.array([[lead(s, w, q, metric) for w in widths] for s in seeds])
            def ci(v):
                idx = rng.integers(0, len(v), size=(B, len(v))); bs = v[idx].mean(axis=1)
                return [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            out[f"{metric}_{name}_pooled"] = ci(mat.mean(axis=1))
            out[f"{metric}_{name}_largest_width"] = ci(mat[:, -1])
            out[f"{metric}_{name}_largest_width_seeds_positive"] = int((mat[:, -1] > 0).sum())
            out[f"{metric}_{name}_largest_width_seeds_zero"] = int((mat[:, -1] == 0).sum())
            v = mat[:, -1]; se = float(v.std(ddof=1) / np.sqrt(len(v))); t7 = 2.364624251592785
            out[f"{metric}_{name}_largest_width_t_interval"] = [float(v.mean() - t7 * se), float(v.mean() + t7 * se)]
            first = mat[:, 0].mean()
            out[f"{metric}_{name}_smallest_width_mean"] = float(first)
    # absolute accuracy at the largest width, final step, both strata, both extreme mixtures
    acc = {}
    for q in (qlo, qhi):
        for r in rows:
            if int(r["width"]) == widths[-1] and float(r["mixture"]) == q:
                k = f"q{q}_frac{float(r['stratum_fraction']):.1f}"
                acc.setdefault(k, []).append(int(r["correct"]) / int(r["n"]))
    out["largest_width_accuracy"] = {k: float(np.mean(v)) for k, v in acc.items()}
    res[folder] = out
json.dump(res, open(OUT / "bits_reversal32.json", "w"), indent=2)
for f, o in res.items():
    print("==", f, "step", o["step"], "widths", o["widths"])
    for k in ["acc_low_pooled", "acc_high_pooled", "acc_low_largest_width", "acc_high_largest_width", "bits_low_pooled", "bits_high_pooled", "bits_low_largest_width", "bits_high_largest_width"]:
        e, lo, hi = o[k]; sc = 100 if k.startswith("acc") else 1
        unit = "pp" if sc == 100 else "bits"
        extra = f" seeds+ {o[k.replace('_largest_width','_largest_width_seeds_positive')]}/{o['seeds']}" if "largest" in k else ""
        if "largest" in k:
            t = o[k.replace("_largest_width", "_largest_width_t_interval")]
            extra += f" zero {o[k.replace('_largest_width','_largest_width_seeds_zero')]} t7 [{sc*t[0]:.3f}, {sc*t[1]:.3f}] smallest-width mean {sc*o[k.replace('_largest_width','_smallest_width_mean')]:.3f}"
        print(f"  {k:26s} {sc*e:8.3f} [{sc*lo:8.3f}, {sc*hi:8.3f}] {unit}{extra}")
    print("  acc@largest:", {k: round(v, 4) for k, v in o["largest_width_accuracy"].items()})
