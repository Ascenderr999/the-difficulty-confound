"""Gates G2 to G5, G7 and the H1 check (Experiment 31). Group data: dict(Y=(n,J) 0/1, block=(n,) int 0..K-1).

Statistics follow PROTOCOL.md section C exactly.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy import stats

import irt_core as ic

TCRIT = {k: stats.t.ppf(0.975, k - 1) for k in range(2, 40)}


def jack(theta_full, theta_loo):
    """Leave-one-block-out jackknife: se and 95% t interval (K-1 degrees of freedom)."""
    th = np.asarray(theta_loo, float)
    K = len(th)
    se = float(np.sqrt((K - 1) / K * np.sum((th - th.mean()) ** 2)))
    t = TCRIT[K]
    return {"est": float(theta_full), "se": se, "lo": float(theta_full - t * se), "hi": float(theta_full + t * se)}


def rank_corr(x, y):
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


# ------------------------------------------------------------------ block sums
def block_sums(g, K=8):
    Y = g["Y"]
    blk = g["block"]
    S = np.stack([Y[blk == k].sum(0) for k in range(K)])          # (K,J)
    cnt = np.array([(blk == k).sum() for k in range(K)], float)
    return S, cnt


def acc_from(S, cnt, blocks, items=None):
    blocks = list(blocks)
    a = S[blocks].sum(0) / cnt[blocks].sum()
    return a if items is None else a[items]


def ordered_splits(blocks, k):
    """All (S, S^c) with S a k-subset of `blocks` and S^c a k-subset of the rest: 70 for (8,4), 140 for (7,3)."""
    out = []
    blocks = list(blocks)
    for Sx in itertools.combinations(blocks, k):
        rest = [b for b in blocks if b not in Sx]
        for Sc in itertools.combinations(rest, k):
            out.append((Sx, Sc))
    return out


def _rowrank_corr(X, Y):
    """Row-wise Spearman correlation of X and Y (splits x items), average ranks for ties."""
    rx = stats.rankdata(X, axis=1)
    ry = stats.rankdata(Y, axis=1)
    rx = rx - rx.mean(1, keepdims=True)
    ry = ry - ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(1) / den


def g2_stats(sums1, sums2, blocks, k, items=None):
    """Average over ordered k-versus-k splits of r_x, r_w1, r_w2 (Spearman) and r_x Pearson."""
    S1, c1 = sums1
    S2, c2 = sums2
    sp = ordered_splits(blocks, k)
    a1 = np.stack([acc_from(S1, c1, Sx, items) for Sx, _ in sp])
    a1c = np.stack([acc_from(S1, c1, Sc, items) for _, Sc in sp])
    a2 = np.stack([acc_from(S2, c2, Sx, items) for Sx, _ in sp])
    a2c = np.stack([acc_from(S2, c2, Sc, items) for _, Sc in sp])
    rx = _rowrank_corr(a1, a2c)
    rw1 = _rowrank_corr(a1, a1c)
    rw2 = _rowrank_corr(a2, a2c)
    xc = a1 - a1.mean(1, keepdims=True)
    yc = a2c - a2c.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        px = (xc * yc).sum(1) / np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
    return float(np.nanmean(rx)), float(np.nanmean(rw1)), float(np.nanmean(rw2)), float(np.nanmean(px))


def g2(g1, g2_, strata, K=8):
    """G2a (pooled) and G2b (within stratum) for two groups. Returns dict with full-sample and jackknife results."""
    s1, s2 = block_sums(g1, K), block_sums(g2_, K)
    blocks = list(range(K))
    out = {}
    def quantities(blocks_, k, items):
        rx, rw1, rw2, px = g2_stats(s1, s2, blocks_, k, items)
        c = np.sqrt(rw1 * rw2) if rw1 * rw2 > 0 else np.nan
        return rx, rw1, rw2, c, px
    # pooled
    rx, rw1, rw2, c, px = quantities(blocks, 4, None)
    loo_D, loo_rx = [], []
    for i in range(K):
        rem = [b for b in blocks if b != i]
        x, w1, w2, cc, _ = quantities(rem, 3, None)
        loo_D.append(x - 0.5 * cc)
        loo_rx.append(x)
    D = rx - 0.5 * c
    out["G2a"] = {"r_x": rx, "r_w1": rw1, "r_w2": rw2, "ceiling_c": c, "r_x_pearson": px, "D": D,
                  "D_jack": jack(D, loo_D), "r_x_jack": jack(rx, loo_rx), "pass": bool(np.isfinite(D) and D <= 0 and jack(D, loo_D)["hi"] < 0),
                  "testable": bool(np.isfinite(c))}
    # within stratum
    out["G2b"] = {}
    ok_all = True
    for t in np.unique(strata):
        items = np.flatnonzero(strata == t)
        rx_t, w1, w2, c_t, px_t = quantities(blocks, 4, items)
        loo_rx_t, loo_ratio = [], []
        for i in range(K):
            rem = [b for b in blocks if b != i]
            x, a_, b_, cc, _ = quantities(rem, 3, items)
            loo_rx_t.append(x)
            loo_ratio.append(x / cc if np.isfinite(cc) and cc > 0 else np.nan)
        ratio = rx_t / c_t if np.isfinite(c_t) and c_t > 0 else np.nan
        jr = jack(rx_t, loo_rx_t)
        jq = jack(ratio, loo_ratio) if np.all(np.isfinite(loo_ratio)) and np.isfinite(ratio) else None
        passed = bool(jr["lo"] > 0 and jq is not None and jq["hi"] < 0.9)
        ok_all &= passed
        out["G2b"][int(t)] = {"r_x": rx_t, "r_w1": w1, "r_w2": w2, "ceiling_c": c_t, "ratio": ratio, "r_x_jack": jr,
                              "ratio_jack": jq, "pass": passed}
    out["G2b_pass"] = bool(ok_all)
    return out


# ------------------------------------------------------------------ G3
def g3_decomp(A, strata):
    """A: (G,J) item accuracy per group. Returns the five sums of squares of PROTOCOL section C."""
    G, J = A.shape
    m = A.mean()
    ss = {}
    ts = np.unique(strata)
    m_s = {t: A[:, strata == t].mean() for t in ts}
    n_s = {t: (strata == t).sum() for t in ts}
    m_g = A.mean(1)
    ss["SS_s"] = G * sum(n_s[t] * (m_s[t] - m) ** 2 for t in ts)
    ss["SS_g"] = J * float(((m_g - m) ** 2).sum())
    ssgs = 0.0
    for gi in range(G):
        for t in ts:
            m_gs = A[gi, strata == t].mean()
            ssgs += n_s[t] * (m_gs - m_g[gi] - m_s[t] + m) ** 2
    ss["SS_gs"] = float(ssgs)
    abar = A.mean(0)
    ms_item = np.array([m_s[t] for t in strata])
    ss["SS_i(s)"] = float(G * ((abar - ms_item) ** 2).sum())
    ssgi = 0.0
    for gi in range(G):
        for t in ts:
            sel = strata == t
            m_gs = A[gi, sel].mean()
            ssgi += float(((A[gi, sel] - m_gs - abar[sel] + m_s[t]) ** 2).sum())
    ss["SS_gi(s)"] = ssgi
    return ss


def g3(groups, strata, K=8):
    sums = [block_sums(g, K) for g in groups]
    def A_of(blocks):
        return np.stack([acc_from(S, c, blocks) for S, c in sums])
    full = g3_decomp(A_of(list(range(K))), strata)
    d_full = full["SS_gs"] - 2 * full["SS_s"]
    r_full = full["SS_gi(s)"] / full["SS_i(s)"]
    loo_d, loo_r = [], []
    for i in range(K):
        d = g3_decomp(A_of([b for b in range(K) if b != i]), strata)
        loo_d.append(d["SS_gs"] - 2 * d["SS_s"])
        loo_r.append(d["SS_gi(s)"] / d["SS_i(s)"])
    ja = jack(d_full, loo_d)
    jb = jack(r_full, loo_r)
    # descriptive noise floor: within-cell variance across seed blocks, expected sampling contribution to SS_gi(s)
    G = len(groups)
    Ab = np.stack([np.stack([S[b] / c[b] for b in range(K)]) for S, c in sums])   # (G,K,J)
    var_blk = Ab.var(axis=1, ddof=1)                                              # (G,J) variance across seed blocks
    noise = float((1 - 1 / G) * var_blk.sum() / K)                                # expected sampling noise in SS_gi(s), leading term
    return {"SS": full, "G3a": {"ratio_gs_over_s": full["SS_gs"] / full["SS_s"], "diff": ja, "pass": bool(full["SS_gs"] >= 2 * full["SS_s"] and ja["lo"] > 0)},
            "G3b": {"ratio": r_full, "jack": jb, "pass": bool(jb["hi"] < 0.25)}, "noise_floor_SS_gi_expected_descriptive": noise,
            "ratio_gi_after_noise_descriptive": float(max(full["SS_gi(s)"] - noise, 0) / full["SS_i(s)"])}


# ------------------------------------------------------------------ fits cache and cross-fit
class FitCache:
    def __init__(self, groups, strata, K=8, kinds=("1pl",)):
        self.groups = groups
        self.strata = strata
        self.K = K
        self.cache = {}

    def rows(self, gi, blocks):
        g = self.groups[gi]
        return np.flatnonzero(np.isin(g["block"], list(blocks)))

    def fit(self, gi, blocks, kind="1pl"):
        key = (gi, tuple(sorted(blocks)), kind)
        if key not in self.cache:
            Y = self.groups[gi]["Y"][self.rows(gi, blocks)]
            self.cache[key] = ic.fit(Y, kind)
        return self.cache[key]

    def fit_strata(self, gi, blocks):
        key = (gi, tuple(sorted(blocks)), "strat")
        if key not in self.cache:
            Y = self.groups[gi]["Y"][self.rows(gi, blocks)]
            J = Y.shape[1]
            b = np.zeros(J)
            sig = {}
            for t in np.unique(self.strata):
                sel = self.strata == t
                f = ic.fit_1pl(Y[:, sel])
                b[sel] = f["b_raw"] - f["b_raw"].mean()
                sig[int(t)] = f["sigma"]
            self.cache[key] = {"b": b, "sigma": sig}
        return self.cache[key]


def _half_draws(strata, rng, n_draws):
    out = []
    for _ in range(n_draws):
        A, B = ic.item_halves(strata, rng)
        out.append((A, B))
        out.append((B, A))
    return out


def crossfit_pair(groups, fc, g_test, g_other, strata, splits, rng, n_draws=5, kinds=("1pl",)):
    """G4 cross-fit for test group g_test, other group g_other. Returns per-split records of (same, other, stratum_other) metrics
    for every test seed block in the split's test side."""
    K = fc.K
    recs = []
    for Sx, Sc in splits:
        fit_same = fc.fit(g_test, Sc)
        fit_oth = fc.fit(g_other, Sc)
        fs_oth = fc.fit_strata(g_other, Sc)
        halves = _half_draws(strata, rng, n_draws)
        Yt = groups[g_test]["Y"]
        rows_all = fc.rows(g_test, Sx)
        blk = groups[g_test]["block"][rows_all]
        acc = {k: {b: [] for b in Sx} for k in ("same", "other", "stratum")}
        for A, B in halves:
            for name, args in (("same", dict(b=fit_same["b_raw"], a=fit_same["a"], sigma=fit_same["sigma"])),
                               ("other", dict(b=fit_oth["b_raw"], a=fit_oth["a"], sigma=fit_oth["sigma"]))):
                p1, p0, X = ic.predict_cells(Yt[rows_all], A, B, args["b"], args["a"], args["sigma"])
                for b in Sx:
                    m = blk == b
                    acc[name][b].append(ic.metrics(p1[m], p0[m], X[m]))
            p1, p0, X = ic.predict_cells(Yt[rows_all], A, B, fs_oth["b"], np.ones(len(fs_oth["b"])), fs_oth["sigma"], strata, True)
            for b in Sx:
                m = blk == b
                acc["stratum"][b].append(ic.metrics(p1[m], p0[m], X[m]))
        recs.append({"S": Sx, "blocks": {k: {b: np.mean(np.array(v), 0) for b, v in d.items()} for k, d in acc.items()}})
    return recs


def g4_from_recs(recs, K=8):
    """Aggregate per-split records to per-block gaps g_b (ce, brier, tvd) and G4a/G4b results."""
    per_block = {k: [[] for _ in range(K)] for k in ("same", "other", "stratum")}
    for r in recs:
        for k in per_block:
            for b, v in r["blocks"][k].items():
                per_block[k][b].append(v)
    M = {k: np.array([np.mean(per_block[k][b], 0) for b in range(K)]) for k in per_block}       # (K,3) ce, brier, tvd
    gap_oth = M["other"] - M["same"]
    gap_str = M["other"] - M["stratum"]
    ce_gap = gap_oth[:, 0]
    mean = float(ce_gap.mean())
    se = float(ce_gap.std(ddof=1) / np.sqrt(K))
    t = TCRIT[K]
    lo, hi = mean - t * se, mean + t * se
    flips = np.array(list(itertools.product([-1, 1], repeat=K)))
    obs = abs(mean)
    p_sf = float(np.mean(np.abs((flips * ce_gap).mean(1)) >= obs - 1e-15))
    num = (M["other"][:, 0] - M["stratum"][:, 0])
    den = ce_gap
    ratio = float(num.mean() / den.mean()) if den.mean() != 0 else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        loo = [float(np.delete(num, i).mean() / np.delete(den, i).mean()) for i in range(K)]
    jr = jack(ratio, loo) if np.isfinite(ratio) and np.all(np.isfinite(loo)) else None
    g4a = bool(np.isfinite(lo) and mean >= 0.05 and lo > 0)
    return {"mean_metrics_same_other_stratum": {k: M[k].mean(0).tolist() for k in M},
            "G4a": {"ce_gap_other_minus_same": {"est": mean, "se": se, "lo": lo, "hi": hi},
                    "brier_gap": float(gap_oth[:, 1].mean()), "tvd_gap": float(gap_oth[:, 2].mean()),
                    "per_block_ce_gap": ce_gap.tolist(), "sign_flip_p_two_sided": p_sf, "pass": g4a},
            "G4b": {"ratio": ratio, "jack": jr, "pass": bool(g4a and np.isfinite(ratio) and ratio >= 0.75),
                    "ce_other_minus_stratum": float(gap_str[:, 0].mean()), "testable": g4a}}


def g5(groups, fc, gi, strata, splits, rng, n_draws=5):
    """Balanced group alone: CE(1PL) - CE(stratum-1PL) per test block, t interval of the per-block means."""
    K = fc.K
    d_blk = [[] for _ in range(K)]
    for Sx, Sc in splits:
        f1 = fc.fit(gi, Sc)
        fs = fc.fit_strata(gi, Sc)
        Yt = groups[gi]["Y"]
        rows = fc.rows(gi, Sx)
        blk = groups[gi]["block"][rows]
        acc = {b: [] for b in Sx}
        for A, B in _half_draws(strata, rng, n_draws):
            p1, p0, X = ic.predict_cells(Yt[rows], A, B, f1["b_raw"], f1["a"], f1["sigma"])
            q1, q0, _ = ic.predict_cells(Yt[rows], A, B, fs["b"], np.ones(len(fs["b"])), fs["sigma"], strata, True)
            for b in Sx:
                m = blk == b
                acc[b].append(ic.metrics(p1[m], p0[m], X[m])[0] - ic.metrics(q1[m], q0[m], X[m])[0])
        for b in Sx:
            d_blk[b].append(np.mean(acc[b]))
    d = np.array([np.mean(v) for v in d_blk])
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(K))
    hi = mean + TCRIT[K] * se
    return {"ce_1pl_minus_ce_stratum1pl": {"est": mean, "se": se, "lo": mean - TCRIT[K] * se, "hi": hi},
            "per_block": d.tolist(), "pass": bool(hi < 0.01)}


# ------------------------------------------------------------------ H1
def h1_check(Y, fit_):
    """Interior items (some right, some wrong): between any two distinct score levels the item with the higher score must
    have strictly smaller b; items with equal score must have equal b (up to 1e-6). Items answered by all or none are ties."""
    s = Y.sum(0)
    n = Y.shape[0]
    interior = (s > 0) & (s < n)
    b = fit_["b"][interior]
    sc = s[interior]
    levels = np.unique(sc)
    ok = True
    for lo_l, hi_l in zip(levels[:-1], levels[1:]):
        if not (b[sc == lo_l].min() > b[sc == hi_l].max()):
            ok = False
    same_level_spread = max([float(np.ptp(b[sc == lv])) for lv in levels] + [0.0])
    return {"n_interior": int(interior.sum()), "n_tied_extreme": int((~interior).sum()), "order_ok": bool(ok),
            "max_b_spread_within_equal_score": same_level_spread,
            "spearman_b_score": float(stats.spearmanr(b, sc)[0]) if interior.sum() > 2 else float("nan")}


# ------------------------------------------------------------------ G7 (families)
def t_statistic(acc_by_model, families, n_draws, rng, cap=6):
    """T for one matrix. acc_by_model: (m, J) 0/1 correctness (rows models); families: dict name -> row indices (>= 6 models)."""
    names = list(families)
    Ts = []
    for _ in range(n_draws):
        sub = {}
        for f in names:
            idx = np.array(families[f])
            if len(idx) > cap:
                idx = rng.choice(idx, cap, replace=False)
            idx = rng.permutation(idx)
            sub[f] = (idx[:3], idx[3:6])
        pair_vals = []
        for f, g in itertools.combinations(names, 2):
            def acc(ix):
                return acc_by_model[ix].mean(0)
            wf = rank_corr(acc(sub[f][0]), acc(sub[f][1]))
            wg = rank_corr(acc(sub[g][0]), acc(sub[g][1]))
            bt = 0.5 * (rank_corr(acc(sub[f][0]), acc(sub[g][0])) + rank_corr(acc(sub[f][1]), acc(sub[g][1])))
            pair_vals.append(0.5 * (wf + wg) - bt)
        Ts.append(np.nanmean(pair_vals))
    return float(np.nanmean(Ts))
