"""E1 (Experiment 31): data check, matrices, and gates on the archived checkpoints.
  python3 e1_checkpoints.py build  ARCHIVE_ROOT OUT
  python3 e1_checkpoints.py run    OUT WORKERS            (all analyses, primary first, resumable)
Datasets: D1 = 03_answer_matched_alignment, D2 = 06_compositional_carry_marginal_matched, D3 = 07_prequential_mdl_and_length_transfer."""
import csv, glob, hashlib, itertools, json, os, sys, time
import multiprocessing as mp
import numpy as np
from scipy import stats

import irt_core as ic
import gates as G

DS = {
    "D1": dict(dir="03_answer_matched_alignment", mix=["0.10", "0.30", "0.50", "0.70", "0.90"], ck=[300, 1000, 3000], widths=[32, 64, 96, 128, 256], primary=3000, J=1872),
    "D2": dict(dir="06_compositional_carry_marginal_matched", mix=["0.10", "0.20", "0.50", "0.80", "0.90"], ck=[300, 1000, 3000], widths=[32, 64, 96, 128, 384], primary=3000, J=2880),
    "D3": dict(dir="07_prequential_mdl_and_length_transfer", mix=["0.10", "0.20", "0.50", "0.80", "0.90"], ck=[0, 100, 300, 1000], widths=[32, 64, 96, 128, 384], primary=1000, J=2880),
}
SEEDS = {"D1": [2101, 2202, 2303, 2404, 2505, 2606, 2707, 2808], "D2": [6101, 6202, 6303, 6404, 6505, 6606, 6707, 6808],
         "D3": [7101, 7202, 7303, 7404, 7505, 7606, 7707, 7808]}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ build + data check
def build(root, out):
    os.makedirs(os.path.join(out, "matrices"), exist_ok=True)
    manifest = {"datasets": {}, "problems": []}
    for dsn, d in DS.items():
        res = os.path.join(root, d["dir"], "expt_v1", "results")
        meta = np.load(os.path.join(res, "heldout_items.npz"), allow_pickle=True)
        a, b, carry, test = meta["a"], meta["b"], meta["carry"], meta["test"]
        cell = meta["cell"] if "cell" in meta.files else None
        J = len(test)
        info = {"n_items": int(J), "items_expected": d["J"], "files": 0, "problems": []}
        if J != d["J"]:
            info["problems"].append("item count differs")
        # twins
        pairs = set(zip(a[test].tolist(), b[test].tolist()))
        info["twin_pairs"] = int(sum(1 for (x, y) in pairs if x != y and (y, x) in pairs))
        info["a_le_b_all"] = bool(np.all(a[test] <= b[test]))
        strata_carry = carry[test]
        if cell is not None:
            c_t = cell[test]
            iso = np.isin(c_t, [1, 2])
            info["cells_vs_carry_consistent"] = bool(np.array_equal(iso, strata_carry == 1) or np.array_equal(iso, strata_carry == 2))
            info["carry_values"] = sorted(set(strata_carry.tolist()))
            info["cell_values"] = sorted(set(c_t.tolist()))
            info["iso_equals_carry1"] = bool(np.array_equal(iso, strata_carry == 1))
            strata = (~iso).astype(int)                                     # 0 = S_iso, 1 = S_comp
            if not np.array_equal(iso, strata_carry == 1):
                info["problems"].append("S_iso (cells 1,2) is not carry == 1: protocol says stop")
        else:
            strata = (strata_carry == 2).astype(int)
            info["carry_values"] = sorted(set(strata_carry.tolist()))
        tm = read_csv(os.path.join(res, "test_metrics.csv"))
        tm_idx = {}
        for r in tm:
            key = (int(r["seed"]), int(r["width"]), round(float(r["mixture"]), 4), int(r["steps"]), int(r["carry_chain"]))
            tm_idx.setdefault(key, []).append(r)
        ctm = read_csv(os.path.join(res, "cell_test_metrics.csv")) if os.path.exists(os.path.join(res, "cell_test_metrics.csv")) else []
        ctm_idx = {(int(r["seed"]), int(r["width"]), round(float(r["mixture"]), 4), int(r["steps"]), int(r["cell_id"])): r for r in ctm}
        if dsn == "D3":
            info["post_mixture_values"] = sorted({r["post_mixture"] for r in tm})
        max_bits_diff = 0.0
        n_mismatch_correct = 0
        n_mismatch_cell = 0
        for mix in d["mix"]:
            for ck in d["ck"]:
                Y = np.zeros((40, J), np.uint8)
                bits = np.zeros((40, J), np.float32)
                rows, seedcol, widcol = 0, [], []
                for si, s in enumerate(SEEDS[dsn]):
                    for w in d["widths"]:
                        fp = os.path.join(res, f"test_{s}_{w}_{mix}_{ck}.npz")
                        z = np.load(fp)
                        info["files"] += 1
                        if not np.array_equal(z["item_id"], test):
                            info["problems"].append(f"item_id order differs in {os.path.basename(fp)}")
                        corr = (z["prediction"] == (a[z["item_id"]] + b[z["item_id"]]))
                        Y[rows] = corr
                        bits[rows] = z["bits"]
                        seedcol.append(s); widcol.append(w)
                        # compare with the repository's per-seed metrics, stratum by stratum
                        for stv in (0, 1):
                            sel = strata == stv
                            carry_val = int(np.unique(strata_carry[sel])[0])
                            key = (s, w, round(float(mix), 4), ck, carry_val)
                            if key not in tm_idx:
                                if ck not in {k[3] for k in tm_idx}:
                                    info.setdefault("stratum_metrics_absent_at_steps", sorted({ck}))     # checked through cell_test_metrics instead
                                else:
                                    info["problems"].append(f"no test_metrics row for {key}")
                                continue
                            r = tm_idx[key][0] if dsn != "D3" else [x for x in tm_idx[key] if float(x["post_mixture"]) == 0.5][0]
                            if int(r["correct"]) != int(corr[sel].sum()):
                                n_mismatch_correct += 1
                            max_bits_diff = max(max_bits_diff, abs(float(r["mean_bits"]) - float(z["bits"][sel].mean())))
                        if cell is not None:
                            for cv in range(4):
                                key = (s, w, round(float(mix), 4), ck, cv)
                                if key in ctm_idx:
                                    sel = c_t == cv
                                    if int(ctm_idx[key]["correct"]) != int(corr[sel].sum()):
                                        n_mismatch_cell += 1
                        rows += 1
                np.savez_compressed(os.path.join(out, "matrices", f"{dsn}_m{mix}_c{ck}.npz"), Y=Y, bits=bits, strata=strata, item_id=test,
                                    seeds=np.array(seedcol), widths=np.array(widcol))
        info["n_mismatch_correct_vs_test_metrics"] = n_mismatch_correct
        info["n_mismatch_correct_vs_cell_test_metrics"] = n_mismatch_cell
        info["max_abs_diff_mean_bits_vs_test_metrics"] = max_bits_diff
        # accuracy_summary.csv (D1): mean over seeds of per-seed accuracy
        if os.path.exists(os.path.join(res, "accuracy_summary.csv")):
            asr = read_csv(os.path.join(res, "accuracy_summary.csv"))
            md = 0.0
            for r in asr:
                mix, ck, w, cv = "%.2f" % float(r["mixture"]), int(r["steps"]), int(r["width"]), int(r["carry_chain"])
                if mix not in d["mix"] or ck not in d["ck"]:
                    continue
                M = np.load(os.path.join(out, "matrices", f"{dsn}_m{mix}_c{ck}.npz"))
                sel_rows = np.flatnonzero(M["widths"] == w)
                sel_items = np.flatnonzero(strata_carry == cv)
                acc = M["Y"][np.ix_(sel_rows, sel_items)].mean()
                md = max(md, abs(acc - float(r["accuracy"])))
            info["max_abs_diff_accuracy_vs_accuracy_summary"] = md
            if md > 1e-9:
                info["problems"].append("accuracy_summary.csv not reproduced to 1e-9")
        if n_mismatch_correct or n_mismatch_cell:
            info["problems"].append("correct counts differ from the repository metrics")
        for fn in sorted(glob.glob(os.path.join(out, "matrices", f"{dsn}_*.npz"))):
            info.setdefault("sha256", {})[os.path.basename(fn)] = sha(fn)
        info["stratum_sizes"] = [int((strata == 0).sum()), int((strata == 1).sum())]
        manifest["datasets"][dsn] = info
        manifest["problems"] += [f"{dsn}: {p}" for p in info["problems"]]
    json.dump(manifest, open(os.path.join(out, "data_check.json"), "w"), indent=1)
    print(json.dumps({k: {kk: (vv[:3] + ["... %d more" % (len(vv) - 3)] if kk == "problems" and len(vv) > 3 else vv) for kk, vv in v.items() if kk != "sha256"} for k, v in manifest["datasets"].items()}, indent=1)[:6000])


# ------------------------------------------------------------------ analyses
def load_group(out, dsn, mix, ck):
    M = np.load(os.path.join(out, "matrices", f"{dsn}_m{mix}_c{ck}.npz"))
    blk = np.arange(40) // 5
    return {"Y": M["Y"].astype(float), "block": blk}, M["strata"]


def j(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def pair_job(out, dsn, ck, gi, gj, full=True):
    d = DS[dsn]
    t0 = time.time()
    tag = f"{dsn}_c{ck}_g{gi}-{gj}"
    path = os.path.join(out, "results", tag + ".json")
    if os.path.exists(path):
        return tag
    g1, strata = load_group(out, dsn, d["mix"][gi], ck)
    g2, _ = load_group(out, dsn, d["mix"][gj], ck)
    groups = [g1, g2]
    r = {"dataset": dsn, "ckpt": ck, "group1": d["mix"][gi], "group2": d["mix"][gj], "primary": bool(ck == d["primary"] and gi == 0 and gj == 4)}
    r["G2"] = G.g2(g1, g2, strata)
    ss = np.random.SeedSequence([20261211, 1, int(dsn[1]), ck, gi, gj])
    fc = G.FitCache(groups, strata)
    splits = [(S, tuple(b for b in range(8) if b not in S)) for S in itertools.combinations(range(8), 4)]
    rng = np.random.default_rng(ss)
    recs = G.crossfit_pair(groups, fc, 0, 1, strata, splits, rng, 5) + G.crossfit_pair(groups, fc, 1, 0, strata, splits, rng, 5)
    r["G4"] = G.g4_from_recs(recs)
    # b agreement: cross-group versus within-group fitted difficulty on disjoint seeds, averaged over the 70 ordered splits
    sp, pe, sw1, pw1, sw2, pw2 = [], [], [], [], [], []
    for Sx, Sc in splits:
        b1x, b1c = fc.fit(0, Sx)["b"], fc.fit(0, Sc)["b"]
        b2x, b2c = fc.fit(1, Sx)["b"], fc.fit(1, Sc)["b"]
        sp.append(G.rank_corr(b1x, b2c)); pe.append(G.pearson(b1x, b2c))
        sw1.append(G.rank_corr(b1x, b1c)); pw1.append(G.pearson(b1x, b1c))
        sw2.append(G.rank_corr(b2x, b2c)); pw2.append(G.pearson(b2x, b2c))
    r["b_agreement"] = {"spearman_cross": float(np.mean(sp)), "pearson_cross": float(np.mean(pe)), "spearman_within_g1": float(np.mean(sw1)),
                        "pearson_within_g1": float(np.mean(pw1)), "spearman_within_g2": float(np.mean(sw2)), "pearson_within_g2": float(np.mean(pw2))}
    d_ = ic.dif_suite(g1["Y"], g2["Y"])
    r["DIF"] = {k: v for k, v in d_.items() if k not in ("p_mh", "p_lr")}
    if r["primary"]:
        pb = [(list(np.flatnonzero(g1["block"] == b)), list(40 + np.flatnonzero(g1["block"] == b))) for b in range(8)]
        lr, p = ic.andersen_type_lr(g1["Y"], g2["Y"], pair_blocks=pb)
        r["Andersen_type"] = {"LR": float(lr), "p_perm": float(p)}
    r["secs"] = round(time.time() - t0, 1)
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    json.dump(r, open(path, "w"), default=j)
    return tag


def group_job(out, dsn, ck):
    d = DS[dsn]
    tag = f"{dsn}_c{ck}_groups"
    path = os.path.join(out, "results", tag + ".json")
    if os.path.exists(path):
        return tag
    t0 = time.time()
    gs, strata = [], None
    for mix in d["mix"]:
        g, strata = load_group(out, dsn, mix, ck)
        gs.append(g)
    r = {"dataset": dsn, "ckpt": ck, "mixtures": d["mix"]}
    r["G3"] = G.g3(gs, strata)
    r["H1"] = {}
    fc = G.FitCache(gs, strata)
    for gi, mix in enumerate(d["mix"]):
        f = fc.fit(gi, range(8))
        r["H1"][mix] = G.h1_check(gs[gi]["Y"], f)
        r["H1"][mix]["converged"] = bool(f.get("converged", True))
    gb = 2
    splits = [(S, tuple(b for b in range(8) if b not in S)) for S in itertools.combinations(range(8), 4)]
    rng = np.random.default_rng(np.random.SeedSequence([20261211, 1, int(dsn[1]), ck, 99]))
    r["G5"] = G.g5(gs, fc, gb, strata, splits, rng, 5)
    r["secs"] = round(time.time() - t0, 1)
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    json.dump(r, open(path, "w"), default=j)
    return tag


def _w(a):
    kind = a[0]
    return pair_job(*a[1:]) if kind == "pair" else group_job(*a[1:])


def run(out, workers):
    tasks = []
    for dsn, d in DS.items():
        tasks.append(("pair", out, dsn, d["primary"], 0, 4))
    for dsn, d in DS.items():
        tasks.append(("group", out, dsn, d["primary"]))
    for dsn, d in DS.items():
        for ck in d["ck"]:
            if ck != d["primary"]:
                tasks.append(("pair", out, dsn, ck, 0, 4))
                tasks.append(("group", out, dsn, ck))
    for dsn, d in DS.items():
        for ck in [d["primary"]] + [c for c in d["ck"] if c != d["primary"]]:
            for gi, gj in itertools.permutations(range(5), 2):
                if gi < gj and not (gi == 0 and gj == 4):
                    tasks.append(("pair", out, dsn, ck, gi, gj))
    with mp.get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
        for k, tag in enumerate(pool.imap_unordered(_w, tasks)):
            print(k, len(tasks), tag, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[2], int(sys.argv[3]))
