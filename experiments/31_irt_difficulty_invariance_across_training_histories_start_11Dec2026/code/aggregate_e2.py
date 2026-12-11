"""Aggregate E2 replicate files into per-cell pass rates with Monte Carlo SEs, calibration verdicts and minimum detectable gaps.
Usage: python3 aggregate_e2.py E2DIR OUT_PREFIX"""
import json, os, sys, glob
import numpy as np

REJECT = ["G2a", "G2b", "G3a", "G4a", "G4b", "MH_holm_any", "LR_holm_any", "AND_sig05", "sig05"]     # pass / flag = evidence of non-invariance
INVAR = ["G3b", "G5"]                                                                # pass = evidence of invariance
PROP = ["MH_prop05", "LR_prop05"]


def load(d):
    cells = {c["name"]: c for c in json.load(open(os.path.join(d, "_cells.json")))}
    rows = {}
    for fn in glob.glob(os.path.join(d, "*.jsonl")):
        nm = os.path.basename(fn)[:-6]
        if nm in cells:
            seen, rr = set(), []
            for l in open(fn):
                r = json.loads(l)
                if r["seed"] not in seen:
                    seen.add(r["seed"]); rr.append(r)
            rows[nm] = rr
    return cells, rows


def is_noeffect(c):
    k = c["cell"]
    if c["kind"] == "g7":
        return k["rho"] == 0.0
    return (k["gamma"] == 0.0 and tuple(k["theta_mu"]) == (0.0, 0.0) and tuple(k["theta_sd"]) == (1.0, 1.0)
            and k["rho"] == 0.0 and k["eta_sd"] == 0.0)


def main(d, prefix):
    cells, rows = load(d)
    out = []
    for nm, c in sorted(cells.items(), key=lambda kv: (kv[1]["tier"], kv[0])):
        rs = rows.get(nm, [])
        n = len(rs)
        rec = {"cell": nm, "tier": c["tier"], "kind": c["kind"], "reps": n, "target": c["reps"], "no_effect": bool(is_noeffect(c)), "params": c["cell"]}
        for g in REJECT + INVAR:
            v = [r[g] for r in rs if g in r]
            if v:
                p = float(np.mean(v))
                rec[g] = {"rate": p, "se": float(np.sqrt(max(p * (1 - p), 0.0) / len(v))), "n": len(v)}
        for g in PROP:
            v = [r[g] for r in rs if g in r]
            if v:
                rec[g] = {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None, "n": len(v)}
        for g in ("ce_gap", "r_x", "ceiling", "G4b_ratio", "rho_b_c", "rho_b_acc", "G5_est", "T", "secs"):
            v = [r[g] for r in rs if g in r and r[g] is not None and np.isfinite(r[g])]
            if v:
                rec[g] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None}
        if rec["no_effect"] and n >= 50:
            cal = {}
            for g in REJECT:
                if g in rec:
                    p, nn = rec[g]["rate"], rec[g]["n"]
                    se = np.sqrt(0.05 * 0.95 / nn)
                    cal[g] = {"rate": p, "within_3se_of_0.05": bool(abs(p - 0.05) <= 3 * se), "side": "above" if p > 0.05 + 3 * se else ("below" if p < 0.05 - 3 * se else "ok")}
            rec["calibration"] = cal
        out.append(rec)
    json.dump(out, open(prefix + ".json", "w"), indent=1, default=float)
    # minimum detectable gap per n in the reference cells
    mdg = {}
    for n in (20, 40, 80, 160):
        for g in (0.5, 1.0, 2.0):
            r = next((x for x in out if x["cell"] == f"ref_g{g}_n{n}_equal_sd1.5_s0.5"), None)
            if r and "G4a" in r and r["reps"] >= 100:
                mdg.setdefault(n, {})[g] = r["G4a"]["rate"]
    json.dump(mdg, open(prefix + "_mdg.json", "w"), indent=1)
    # markdown table
    lines = ["| cell | reps/target | G2a | G2b | G3a | G3b | G4a | G4b | G5 | MH holm | LR holm | MH p<.05 | LR p<.05 | G7 | CE gap |", "|" + "---|" * 15]
    def f(r, g):
        return "%.3f±%.3f" % (r[g]["rate"], r[g]["se"]) if g in r else ""
    for r in out:
        if r["reps"] == 0:
            continue
        gm = lambda g: ("%.3f" % r[g]["mean"]) if g in r else ""
        lines.append("| %s | %d/%d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["cell"], r["reps"], r["target"], f(r, "G2a"), f(r, "G2b"), f(r, "G3a"), f(r, "G3b"), f(r, "G4a"), f(r, "G4b"), f(r, "G5"),
            f(r, "MH_holm_any"), f(r, "LR_holm_any"), gm("MH_prop05"), gm("LR_prop05"), f(r, "sig05"), gm("ce_gap")))
    open(prefix + ".md", "w").write("\n".join(lines) + "\n")
    done = sum(1 for r in out if r["reps"] >= r["target"])
    print(f"cells with target reached: {done}/{len(out)}; cells started: {sum(1 for r in out if r['reps']>0)}; total reps {sum(r['reps'] for r in out)}")
    print("calibration (no-effect cells):")
    for r in out:
        if "calibration" in r:
            above = {g: round(v["rate"], 3) for g, v in r["calibration"].items() if v["side"] == "above"}
            below = {g: round(v["rate"], 3) for g, v in r["calibration"].items() if v["side"] == "below"}
            print(" ", r["cell"], r["reps"], "ANTICONSERVATIVE (above 0.05 by > 3 SE):", above, "| conservative (below):", below)
    print("G4a pass rate in reference cells:", mdg)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
