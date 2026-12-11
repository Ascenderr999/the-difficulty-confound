"""Turn the saved E1 results into markdown tables.  Usage: python3 summarize_e1.py E1DIR OUT.md"""
import sys, os, json, glob


def f(x, n=3):
    return "n/a" if x is None else (f"{x:.{n}f}" if isinstance(x, (int, float)) else str(x))


def ci(d):
    return f"{f(d['est'])} [{f(d['lo'])}, {f(d['hi'])}]" if d and d.get("lo") is not None else "n/a"


def main(out, md):
    R = {}
    for p in glob.glob(os.path.join(out, "results", "*.json")):
        R[os.path.basename(p)[:-5]] = json.load(open(p))
    L = []
    L.append("## E1 pair gates (lowest vs highest mixture, group 0 vs 4), every archived checkpoint\n")
    L.append("Gap = other-mixture minus same-mixture cross-fit CE (nats; positive = a difficulty fitted on the other mixture predicts worse). 95% jackknife intervals over 8 seed blocks.\n")
    L.append("| set | step | CE gap [CI] | Brier gap | TVD gap (5-model-block mean) | G4a | ratio (G4b) [CI] | G4b | cross-group Spearman (Pearson) | within-group ceiling | G2a | G2b | MH>5% | LR>5% |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    keys = sorted((k for k in R if k.endswith("_g0-4")), key=lambda k: (k[:2], int(k.split("_c")[1].split("_")[0])))
    for k in keys:
        r = R[k]
        g4, g2, b = r["G4"], r["G2"], r["b_agreement"]
        a, bb = g4["G4a"], g4["G4b"]
        L.append(f"| {r['dataset']} | {r['ckpt']}{' (primary)' if r['primary'] else ''} | {ci(a.get('ce_gap_other_minus_same'))} | {f(a.get('brier_gap'))} | {f(a.get('tvd_gap'))} | {a.get('pass')} | {ci(bb.get('jack'))} | {bb.get('pass')} | {f(b['spearman_cross'])} ({f(b['pearson_cross'])}) | {f(g2['G2a'].get('ceiling_c'))} | {g2['G2a'].get('pass')} | {g2.get('G2b_pass')} | {f(r['DIF'].get('mh_prop_p05'))} | {f(r['DIF'].get('lr_prop_p05'))} |")
    L.append("\n## E1 group gates (all five mixtures), every archived checkpoint\n")
    L.append("| set | step | G3a diff of SS(group x stratum) minus 2 x SS(stratum) [CI] | G3a | G3b ratio [CI] | G3b | G5 CE(1PL) minus CE(stratum-1PL) [CI] | H1 order ok (all mixtures) |")
    L.append("|---|---|---|---|---|---|---|---|")
    keys = sorted((k for k in R if k.endswith("_groups")), key=lambda k: (k[:2], int(k.split("_c")[1].split("_")[0])))
    for k in keys:
        r = R[k]
        g3, g5 = r["G3"], r["G5"]
        h1 = all(v.get("order_ok") for v in r["H1"].values())
        L.append(f"| {r['dataset']} | {r['ckpt']} | {ci(g3['G3a'].get('diff'))} | {g3['G3a'].get('pass')} | {ci(g3['G3b'].get('jack'))} | {g3['G3b'].get('pass')} | {ci(g5.get('ce_1pl_minus_ce_stratum1pl'))} | {h1} |")
    L.append("\n## E1 primary-pair Andersen-type likelihood-ratio test\n")
    for k in keys:
        pass
    for k in sorted(R):
        if "Andersen_type" in R[k]:
            a = R[k]["Andersen_type"]
            L.append(f"- {R[k]['dataset']} step {R[k]['ckpt']}: LR {f(a['LR'],1)}, permutation p {f(a['p_perm'],4)}")
    open(md, "w").write("\n".join(L) + "\n")
    print(len(R), "result files ->", md)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
