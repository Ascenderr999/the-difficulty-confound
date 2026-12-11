"""E3 (Experiment 31): G7 on the WILD response matrices. Usage: python3 e3_wild.py PARQUET EXP71_SCRIPTS_DIR FAMILY_JSON OUT [WORKERS]
T (two eligible families): exact average over all within-subset 3-versus-3 splits of two 6-model subsets (a dated amendment to
PROTOCOL.md replaces the 200 random 3-set draws by this exact average); observed T averages 200 random 6-subsets of the larger
family; the null permutes family labels inside ability terciles of one random 6-subset pair, 20,000 times."""
import itertools, json, os, sys, time, hashlib
import multiprocessing as mp
import numpy as np
from scipy import stats

SUBS = [np.array(c) for c in itertools.combinations(range(6), 3)]           # 20 3-subsets of 6 members
IDX = np.array(SUBS)                                                        # (20,3)
COMP = np.array([[m for m in range(6) if m not in c] for c in SUBS])        # complementary 3-subset
POS = {tuple(c): i for i, c in enumerate(SUBS)}
COMP_ID = np.array([POS[tuple(c)] for c in COMP])


def _ranks(Y6):
    """Y6: (6, J) scores of 6 models. Returns standardised rank vectors of the 20 3-subset mean-scores, shape (20, J)."""
    S = Y6[IDX].mean(1)                                                     # (20, J)
    R = stats.rankdata(S, axis=1)
    R = R - R.mean(1, keepdims=True)
    n = np.sqrt((R ** 2).sum(1, keepdims=True))
    return R / np.where(n > 0, n, np.nan)


def T_exact(Yf, Yg):
    """Within minus between agreement for two 6-model sets (exact average over their 3-v-3 splits)."""
    Rf, Rg = _ranks(Yf), _ranks(Yg)
    wf = np.nanmean((Rf * Rf[COMP_ID]).sum(1))                              # mean over all 20 ordered splits of corr(S, S^c)
    wg = np.nanmean((Rg * Rg[COMP_ID]).sum(1))
    between = np.nanmean(Rf @ Rg.T)                                         # mean over all 20 x 20 pairs of 3-sets
    return 0.5 * (wf + wg) - between


def run_matrix(args):
    name, Y, models, fam_of, n_perm, n_draws, seed_key = args
    t0 = time.time()
    keep = ~np.isnan(Y).any(0)
    Y = Y[:, keep]
    fams = sorted({f for f in fam_of.values()})
    members = {f: [i for i, m in enumerate(models) if fam_of[m] == f] for f in fams}
    elig = [f for f in fams if len(members[f]) >= 6 and f != "other"]
    out = {"matrix": name, "n_items_kept": int(keep.sum()), "n_items_dropped": int((~keep).sum()), "eligible_families": elig}
    if len(elig) < 2:
        out["testable"] = False
        return out
    f1, f2 = elig[:2]
    rng = np.random.default_rng(np.random.SeedSequence([20261211, 3, seed_key]))

    def draw_sets():
        a = rng.choice(members[f1], 6, replace=False) if len(members[f1]) > 6 else np.array(members[f1])
        b = rng.choice(members[f2], 6, replace=False) if len(members[f2]) > 6 else np.array(members[f2])
        return a, b
    Ts = []
    for _ in range(n_draws):
        a, b = draw_sets()
        Ts.append(T_exact(Y[a], Y[b]))
    T_obs = float(np.nanmean(Ts))
    # null: one random subset pair, labels permuted inside ability terciles
    a, b = draw_sets()
    pool = np.r_[a, b]
    lab = np.r_[np.zeros(6, int), np.ones(6, int)]
    acc = Y[pool].mean(1)
    order = np.argsort(acc, kind="stable")
    terc = np.array_split(order, 3)
    ge = 0
    Tn = np.empty(n_perm)
    for k in range(n_perm):
        pl = lab.copy()
        for t in terc:
            pl[t] = rng.permutation(pl[t])
        ia, ib = np.flatnonzero(pl == 0), np.flatnonzero(pl == 1)
        Tn[k] = T_exact(Y[pool[ia]], Y[pool[ib]])
        ge += Tn[k] >= T_obs
    out.update({"testable": True, "families": [f1, f2], "T_obs": T_obs, "T_obs_sd_over_draws": float(np.nanstd(Ts)),
                "p": float((1 + ge) / (n_perm + 1)), "null_mean": float(np.nanmean(Tn)), "null_q95": float(np.nanquantile(Tn, 0.95)),
                "n_perm": n_perm, "secs": round(time.time() - t0, 1)})
    return out


def holm_count(ps, alpha=0.05):
    o = np.argsort(ps)
    m = len(ps)
    c = 0
    for k, i in enumerate(o):
        if ps[i] <= alpha / (m - k):
            c += 1
        else:
            break
    return c


if __name__ == "__main__":
    parquet, scripts, famjson, outdir = sys.argv[1:5]
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    n_perm = int(os.environ.get("E3_PERMS", 20000))
    os.makedirs(outdir, exist_ok=True)
    sys.path.insert(0, scripts)
    import realdata as R
    assert (R.BASE, R.CAP, R.MIN_ITEMS) == (20261130, 2000, 250)
    h = hashlib.sha256(open(parquet, "rb").read()).hexdigest()
    mats, meta = R.build_matrices(parquet)
    fam_tab = json.load(open(famjson))
    fam_of = {r["model"]: r["family"] for r in fam_tab}
    lin_of = {r["model"]: r["lineage"] for r in fam_tab}
    models = meta["models"]
    assert all(m in fam_of for m in models), "family table does not cover the models"
    # merged variant: one model per lineage (alphabetically first name); family ids kept, so Qwen may fall below 6
    first = {}
    for m in sorted(models):
        first.setdefault(lin_of[m], m)
    keep_idx = [i for i, m in enumerate(models) if first[lin_of[m]] == m]
    tasks = [(n, Y, i) for i, (n, (Y, keys)) in enumerate([(k, v) for k, v in mats.items() if k != "pooled"])]
    jobs, jobs_m = [], []
    for ti, (n, Y, _) in enumerate(tasks):
        jobs.append((n, Y, models, fam_of, n_perm, 200, ti))
        mm = [models[i] for i in keep_idx]
        jobs_m.append((n + "|merged", Y[keep_idx], mm, fam_of, n_perm, 200, 1000 + ti))
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(run_matrix, jobs, chunksize=1)
        resm = pool.map(run_matrix, jobs_m, chunksize=1)
    summ = {"parquet_sha256": h, "n_matrices": len(res), "models": len(models), "tasks_kept": meta["tasks_kept"]}
    for tag, rr in (("main", res), ("merged", resm)):
        tt = [r for r in rr if r.get("testable")]
        ps = np.array([r["p"] for r in tt]) if tt else np.array([])
        summ[tag] = {"n_testable": len(tt), "holm_significant": int(holm_count(ps)) if len(ps) else 0,
                     "n_unadjusted_p_le_0.05": int((ps <= 0.05).sum()) if len(ps) else 0,
                     "threshold_one_third": int(np.ceil(len(rr) / 3)), "G7_pass": bool(len(ps) and holm_count(ps) >= np.ceil(len(rr) / 3)),
                     "median_T": float(np.median([r["T_obs"] for r in tt])) if tt else None}
    json.dump({"summary": summ, "main": res, "merged": resm}, open(os.path.join(outdir, "e3_results.json"), "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))
