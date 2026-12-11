"""Turn e3_results.json into markdown tables.  Usage: python3 summarize_e3.py E3_RESULTS.json OUT.md"""
import sys, json


def main(src, md):
    r = json.load(open(src))
    L = []
    for name in ("main", "merged"):
        rows = r[name]
        s = r["summary"][name]
        L.append(f"## E3 WILD, {'all 65 models' if name == 'main' else 'one model per lineage'}\n")
        L.append(f"Testable matrices {s['n_testable']}; significant after Holm over {s['n_testable']}: {s['holm_significant']}; unadjusted p <= 0.05: {s['n_unadjusted_p_le_0.05']}; G7 threshold {s['threshold_one_third']}; G7 pass: {s['G7_pass']}; median T {s['median_T']:.4f}.\n")
        L.append("| matrix | items | T (within minus between Spearman) | 95th pct of null | p | Holm-significant |")
        L.append("|---|---|---|---|---|---|")
        rows = [x for x in rows if x.get("testable")]
        ps = sorted(x["p"] for x in rows)
        m = len(ps)
        # Holm step-down on the sorted p-values
        holm = {}
        run = False
        order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
        rej = True
        for k, i in enumerate(order):
            rej = rej and rows[i]["p"] <= 0.05 / (m - k)
            holm[i] = rej
        for i, x in enumerate(rows):
            L.append(f"| {x['matrix']} | {x['n_items_kept']} | {x['T_obs']:.4f} | {x['null_q95']:.4f} | {x['p']:.4f} | {holm[i]} |")
        L.append("")
    open(md, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
