"""E2 simulation (Experiment 31): data generation and one-replicate gate evaluation. See PROTOCOL.md section D."""
from __future__ import annotations

import itertools
import numpy as np
from scipy import stats

import irt_core as ic
import gates as G

SPLITS_FULL = [(S, tuple(b for b in range(8) if b not in S)) for S in itertools.combinations(range(8), 4)]


def blocks_of(n):
    base = np.arange(n) % 8
    return np.sort(base)


def make_cell(**kw):
    c = dict(gamma=0.0, sigE=0.5, n=40, a_kind="equal", sd_c=1.0, mu=(1.0, -1.0), theta_mu=(0.0, 0.0), theta_sd=(1.0, 1.0),
             rho=0.0, strata=(500, 500), eta_sd=0.0, label="main")
    c.update(kw)
    return c


def gen(cell, rng):
    """Two groups of models answering the same items. Returns (Y1, Y2, blocks, types, c, aj, theta1, theta2, z1, z2)."""
    sizes = cell["strata"]
    types = np.concatenate([np.full(sz, t) for t, sz in enumerate(sizes)])
    J = len(types)
    c = rng.normal(0, cell["sd_c"], J)
    aj = np.ones(J) if cell["a_kind"] == "equal" else np.exp(rng.normal(0, 0.4, J))
    n = cell["n"]
    blk = blocks_of(n)
    sign = np.array([1.0 if t % 2 == 0 else -1.0 for t in range(len(sizes))])[types]      # +z on even types, -z on odd types
    gam_j = cell["gamma"] + (rng.normal(0, cell["eta_sd"], J) if cell["eta_sd"] > 0 else np.zeros(J))
    delta = rng.normal(0, 1, (8, J)) * np.sqrt(cell["rho"])                                 # shared across groups (paired seeds)
    out = []
    for g in range(2):
        th = rng.normal(cell["theta_mu"][g], cell["theta_sd"][g], n)
        z = rng.normal(cell["mu"][g], cell["sigE"], n)
        lg = aj[None, :] * (th[:, None] - c[None, :]) + gam_j[None, :] * sign[None, :] * z[:, None] + delta[blk]
        Y = (rng.random((n, J)) < 1.0 / (1.0 + np.exp(-lg))).astype(float)
        out.append((Y, th, z))
    return out[0][0], out[1][0], blk, types, c, aj


def one_replicate(cell, seed, thinned=True, do_dif=True, cell_idx=0):
    rng = np.random.default_rng(np.random.SeedSequence([20261211, 2, cell_idx, seed]))
    Y1, Y2, blk, types, c, aj = gen(cell, rng)
    g1 = {"Y": Y1, "block": blk}
    g2_ = {"Y": Y2, "block": blk}
    res = {}
    r2 = G.g2(g1, g2_, types)
    res["G2a"] = int(r2["G2a"]["pass"])
    res["G2a_testable"] = int(r2["G2a"]["testable"])
    res["G2b"] = int(r2["G2b_pass"])
    res["r_x"] = r2["G2a"]["r_x"]
    res["ceiling"] = r2["G2a"]["ceiling_c"]
    r3 = G.g3([g1, g2_], types)
    res["G3a"] = int(r3["G3a"]["pass"])
    res["G3b"] = int(r3["G3b"]["pass"])
    fc = G.FitCache([g1, g2_], types)
    srng = np.random.default_rng(np.random.SeedSequence([20261211, 2, 0]))
    if thinned:
        idx = srng.choice(len(SPLITS_FULL), 8, replace=False)
        splits = [SPLITS_FULL[i] for i in sorted(idx)]
        nd = 2
    else:
        splits = SPLITS_FULL
        nd = 5
    drng = np.random.default_rng(np.random.SeedSequence([20261211, 2, cell_idx, seed, 1]))
    recs = G.crossfit_pair([g1, g2_], fc, 0, 1, types, splits, drng, nd) + G.crossfit_pair([g1, g2_], fc, 1, 0, types, splits, drng, nd)
    r4 = G.g4_from_recs(recs)
    res["G4a"] = int(r4["G4a"]["pass"])
    res["G4b"] = int(r4["G4b"]["pass"])
    res["ce_gap"] = r4["G4a"]["ce_gap_other_minus_same"]["est"]
    res["G4b_ratio"] = r4["G4b"]["ratio"]
    # G5 on a balanced single-history group: group 1 of a cell with mu = (0, 0) is built by the caller; here group 1 as is
    r5 = G.g5([g1, g2_], fc, 0, types, splits, drng, nd)
    res["G5"] = int(r5["pass"])
    res["G5_est"] = r5["ce_1pl_minus_ce_stratum1pl"]["est"]
    # fitted b versus complexity and accuracy (all models of group 1, one fit)
    f = ic.fit_1pl(Y1)
    res["rho_b_c"] = float(stats.spearmanr(f["b"], c)[0])
    res["rho_b_acc"] = float(stats.spearmanr(f["b"], Y1.mean(0))[0])
    if do_dif:
        d = ic.dif_suite(Y1, Y2)
        res["MH_prop05"] = d["mh_prop_p05"]
        res["LR_prop05"] = d["lr_prop_p05"]
        res["MH_holm_any"] = int(d["mh_holm"] > 0)
        res["LR_holm_any"] = int(d["lr_holm"] > 0)
        res["MH_holm_n"] = int(d["mh_holm"])
        res["LR_holm_n"] = int(d["lr_holm"])
    if cell.get("andersen"):
        n = len(Y1)
        pb = [(list(np.flatnonzero(blk == b)), list(n + np.flatnonzero(blk == b))) for b in range(8)]
        lr, p = ic.andersen_type_lr(Y1, Y2, pair_blocks=pb)
        res["AND_p"] = float(p)
        res["AND_sig05"] = int(p < 0.05)
    return res


# ------------------------------------------------------------------ G7 (family) simulation
def _mid_ranks(sums, nlev=4):
    """Mid-ranks of integer-valued rows (values 0..nlev-1) along the last axis."""
    sh = sums.shape
    cnt = np.stack([(sums == v).sum(-1) for v in range(nlev)], -1)                  # (..., nlev)
    before = np.cumsum(cnt, -1) - cnt
    table = before + (cnt + 1) / 2.0
    return np.take_along_axis(table, sums, axis=-1)


def _T_batch(M, fam_idx, rng, n_draws, cap=6):
    """T averaged over n_draws random draws. M: (m, J) 0/1 ints; fam_idx: list (one per family) of row-index arrays."""
    k = len(fam_idx)
    sets = np.empty((n_draws, k, 2, 3), int)
    for f, idx in enumerate(fam_idx):
        idx = np.asarray(idx)
        keys = rng.random((n_draws, len(idx))).argsort(1)[:, :6]
        pick = idx[keys]                                                    # (D, 6) random 6-subset in random order
        sets[:, f, 0] = pick[:, :3]
        sets[:, f, 1] = pick[:, 3:6]
    sums = M[sets].sum(3)                                                   # (D, k, 2, J)
    R = _mid_ranks(sums)
    R = R - R.mean(-1, keepdims=True)
    nr = np.sqrt((R ** 2).sum(-1))
    R = R / np.where(nr > 0, nr, np.nan)[..., None]
    C = np.einsum("dfsj,dgtj->dfsgt", R, R)                                 # (D,k,2,k,2)
    w = np.stack([C[:, f, 0, f, 1] for f in range(k)], 1)                   # (D,k) within-family agreement
    vals = []
    for f in range(k):
        for g in range(f + 1, k):
            bt = 0.5 * (C[:, f, 0, g, 0] + C[:, f, 1, g, 1])
            vals.append(0.5 * (w[:, f] + w[:, g]) - bt)
    return float(np.nanmean(np.mean(vals, 0)))


def g7_replicate(cell, seed, cell_idx=0, n_perm=999, n_draws=60):
    """G7 test on one simulated matrix: k families of given sizes, family-specific item difficulty shifts of variance rho."""
    rng = np.random.default_rng(np.random.SeedSequence([20261211, 7, cell_idx, seed]))
    sizes = cell["fam_sizes"]
    J = cell["J"]
    c = rng.normal(0, cell["sd_c"], J)
    rows, fam = [], []
    for f, sz in enumerate(sizes):
        delta = rng.normal(0, np.sqrt(cell["rho"]), J)
        th = rng.normal(0, 1, sz)
        lg = th[:, None] - c[None, :] - delta[None, :]
        rows.append((rng.random((sz, J)) < 1 / (1 + np.exp(-lg))).astype(np.int64))
        fam += [f] * sz
    M = np.vstack(rows)
    fam = np.array(fam)
    k = len(sizes)
    obs = _T_batch(M, [np.flatnonzero(fam == f) for f in range(k)], rng, n_draws)
    ability = M.mean(1)
    order = np.argsort(ability, kind="stable")
    terc = np.array_split(order, 3)
    ge = 0
    for _ in range(n_perm):
        lab = fam.copy()
        for t in terc:
            lab[t] = rng.permutation(lab[t])
        Tn = _T_batch(M, [np.flatnonzero(lab == f) for f in range(k)], rng, n_draws)
        ge += Tn >= obs
    p = (1 + ge) / (n_perm + 1)
    return {"T": obs, "p": float(p), "sig05": int(p <= 0.05)}
