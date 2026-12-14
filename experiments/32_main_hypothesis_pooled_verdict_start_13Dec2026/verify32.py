#!/usr/bin/env python3
"""Exp 32 verifier: checks recompute32.json and bits_reversal32.json against the frozen intervention
summaries (it does not parse results.md). Exit 0 = VERIFY PASS."""
import json, sys, pathlib
ROOT = pathlib.Path(sys.argv[1]); R = pathlib.Path(sys.argv[2])
rc = json.load(open(R / "recompute32.json")); br = json.load(open(R / "bits_reversal32.json"))
fails = []
names = {"03": "03_answer_matched_alignment", "04": "04_monotone_ridge_heldout_addition", "06": "06_compositional_carry_marginal_matched"}
for k, folder in names.items():
    fz = json.load(open(ROOT / "experiments/archive" / folder / "expt_v1/results/intervention_summary.json"))
    if fz.get("status") != "SUPPORTED": fails.append(f"{k} frozen status {fz.get('status')}")
    for stat in ("e_low", "e_high"):
        f = fz["statistics"][stat]; a = rc["studies"][k]["stats"][stat]; b = br[folder]["acc_" + stat[2:] + "_pooled"]
        if abs(f["estimate"] - a["estimate"]) > 1e-9: fails.append(f"{k} {stat} point recompute32 {a['estimate']} vs frozen {f['estimate']}")
        if abs(f["estimate"] - b[0]) > 1e-9: fails.append(f"{k} {stat} point test_metrics {b[0]} vs frozen {f['estimate']}")
        for i, key in ((1, "lo"), (2, "hi")):
            if abs(f[key] - a[key]) > 0.001: fails.append(f"{k} {stat} {key} recompute32 off by >0.1pp")
            if abs(f[key] - b[i]) > 0.001: fails.append(f"{k} {stat} {key} test_metrics off by >0.1pp")
        if a["estimate"] < 0.10 or a["lo"] <= 0: fails.append(f"{k} {stat} fails the frozen gate (estimate >= 10 points, lower bound > 0)")
    # Study 06's cited gate is the pure contrast (720-item cells); 05's pretraining reversal also has e_low/e_high
    extra = {"06": ["pure_single_vs_double_low", "pure_double_vs_single_high"]}
    for stat in extra.get(k, []):
        f = fz["statistics"][stat]; a = rc["studies"][k]["stats"][stat]
        if abs(f["estimate"] - a["estimate"]) > 1e-9: fails.append(f"{k} {stat} point mismatch")
        for key in ("lo", "hi"):
            if abs(f[key] - a[key]) > 0.001: fails.append(f"{k} {stat} {key} off by >0.1pp")
        if a["estimate"] < 0.10 or a["lo"] <= 0: fails.append(f"{k} {stat} fails the frozen gate")
        if not a["slope_per_doubling"]["hi"] < 0: fails.append(f"{k} {stat} width slope not negative")
    o = br[folder]
    for m in ("acc", "bits"):
        for side in ("low", "high"):
            e, lo, hi = o[f"{m}_{side}_largest_width"]
            if lo <= 0: fails.append(f"{k} {m}_{side} at largest width: lower bound {lo} <= 0")
    for stat in ("e_low", "e_high"):
        s = rc["studies"][k]["stats"][stat]["slope_per_doubling"]
        if not s["hi"] < 0: fails.append(f"{k} {stat} width slope not negative")
fz5 = json.load(open(ROOT / "experiments/archive/05_pretraining_history_and_retention/expt_v1/results/intervention_summary.json"))
for stat in ("e_low", "e_high"):
    f = fz5["statistics"][stat]; a = rc["studies"]["05"]["stats"][stat]
    if abs(f["estimate"] - a["estimate"]) > 1e-9: fails.append(f"05 {stat} point mismatch")
    for key in ("lo", "hi"):
        if abs(f[key] - a[key]) > 0.001: fails.append(f"05 {stat} {key} off by >0.1pp")
    if a["estimate"] < 0.10 or a["lo"] <= 0: fails.append(f"05 {stat} fails the frozen gate")
    if not a["slope_per_doubling"]["hi"] < 0: fails.append(f"05 {stat} width slope not negative")
print("\n".join(fails) if fails else "all checks passed")
print("VERIFY PASS" if not fails else "VERIFY FAIL"); sys.exit(1 if fails else 0)
