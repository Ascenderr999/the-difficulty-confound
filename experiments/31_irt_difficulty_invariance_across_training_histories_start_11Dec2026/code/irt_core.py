"""Marginal-maximum-likelihood Rasch (1PL) and 2PL fits, posterior-predictive scoring, DIF tests (Experiment 31).

All fits are EM with a 41-node ability grid on [-8, 8]; no probability clipping. See PROTOCOL.md section B.
Y is an (n models x J items) 0/1 array without missing cells.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import expit, logsumexp, log_expit

NODES = np.linspace(-8.0, 8.0, 41)
PRIOR_B_SD = 2.0
PRIOR_LOGA_SD = 0.5


def _lw(sigma):
    lw = -0.5 * (NODES / sigma) ** 2
    return lw - logsumexp(lw)


def _softplus(x):
    return np.logaddexp(0.0, x)


def fit_1pl(Y, max_cycles=500, tol=1e-6, sigma0=1.0, newton_steps=3):
    """MAP-in-b, marginal-in-ability Rasch fit. Returns dict(b_raw, b, sigma, ll, cycles, converged).

    b_raw pairs with the ability prior N(0, sigma^2); b = b_raw - mean(b_raw) is the reported, centred difficulty.
    """
    Y = np.asarray(Y, dtype=float)
    n, J = Y.shape
    r = Y.sum(1)
    s = Y.sum(0)
    pm = np.clip(s / n, 0.02, 0.98)
    b = -np.log(pm / (1 - pm))
    sigma = sigma0
    tau2 = PRIOR_B_SD ** 2
    th = NODES
    ll_old = -np.inf
    converged = False
    for cyc in range(1, max_cycles + 1):
        lw = _lw(sigma)
        S = _softplus(th[:, None] - b[None, :]).sum(1)              # (Q,)
        lp = lw[None, :] + np.outer(r, th) - S[None, :]              # (n,Q)
        lse = logsumexp(lp, axis=1)
        post = np.exp(lp - lse[:, None])
        Nq = post.sum(0)
        bn = b.copy()
        for _ in range(newton_steps):
            p = expit(th[:, None] - bn[None, :])                    # (Q,J)
            g = Nq @ p - s - bn / tau2
            H = -(Nq @ (p * (1 - p))) - 1.0 / tau2
            bn = bn - np.clip(g / H, -2.0, 2.0)
        sigma_n = float(np.sqrt(max((Nq * th ** 2).sum() / n, 1e-4)))
        sigma_n = min(max(sigma_n, 0.05), 6.0)
        ll = float(lse.sum() - (s * bn).sum())
        step = np.max(np.abs(bn - b))
        b, sigma = bn, sigma_n
        if step < tol and abs(ll - ll_old) < 1e-9 * max(1.0, abs(ll)):
            converged = True
            break
        ll_old = ll
    mu = float(b.mean())
    return {"model": "1pl", "b_raw": b, "b": b - mu, "mu": mu, "sigma": sigma, "ll": ll, "cycles": cyc,
            "converged": bool(converged), "a": np.ones(J)}


def fit_2pl(Y, max_cycles=300, tol=1e-5, newton_steps=3):
    Y = np.asarray(Y, dtype=float)
    n, J = Y.shape
    s = Y.sum(0)
    pm = np.clip(s / n, 0.02, 0.98)
    b = -np.log(pm / (1 - pm))
    la = np.zeros(J)
    th = NODES
    lw = _lw(1.0)
    ll_old = -np.inf
    converged = False
    tau2 = PRIOR_B_SD ** 2
    ta2 = PRIOR_LOGA_SD ** 2
    for cyc in range(1, max_cycles + 1):
        a = np.exp(la)
        eta = a[None, :] * (th[:, None] - b[None, :])                # (Q,J)
        S = _softplus(eta).sum(1)
        w = Y @ a                                                     # (n,)
        lp = lw[None, :] + np.outer(w, th) - S[None, :]
        lse = logsumexp(lp, axis=1)
        post = np.exp(lp - lse[:, None])
        Nq = post.sum(0)
        R = post.T @ Y                                                # (Q,J)
        lan, bn = la.copy(), b.copy()
        for _ in range(newton_steps):
            an = np.exp(lan)
            eta = an[None, :] * (th[:, None] - bn[None, :])
            p = expit(eta)
            e = R - Nq[:, None] * p
            W = Nq[:, None] * p * (1 - p)
            g_l = (e * eta).sum(0) - lan / ta2
            g_b = -an * e.sum(0) - bn / tau2
            H_ll = -(W * eta ** 2).sum(0) - 1.0 / ta2
            H_lb = an * (W * eta).sum(0)
            H_bb = -(an ** 2) * W.sum(0) - 1.0 / tau2
            det = H_ll * H_bb - H_lb ** 2
            d_l = (H_bb * g_l - H_lb * g_b) / det
            d_b = (-H_lb * g_l + H_ll * g_b) / det
            lan = lan - np.clip(d_l, -0.5, 0.5)
            bn = bn - np.clip(d_b, -2.0, 2.0)
            lan = np.clip(lan, -3.0, 3.0)
        a_n = np.exp(lan)
        ll = float(lse.sum() - ((Y * (a_n * bn)[None, :]).sum()))
        step = max(np.max(np.abs(bn - b)), np.max(np.abs(lan - la)))
        la, b = lan, bn
        if step < tol:
            converged = True
            break
    mu = float(b.mean())
    return {"model": "2pl", "b_raw": b, "b": b - mu, "mu": mu, "sigma": 1.0, "ll": ll, "cycles": cyc,
            "converged": bool(converged), "a": np.exp(la)}


def fit(Y, kind="1pl", **kw):
    return fit_1pl(Y, **kw) if kind == "1pl" else fit_2pl(Y, **kw)


def center_within(b_raw, strata):
    """Centre b to mean 0 inside each stratum (strata: int array over items)."""
    b = np.asarray(b_raw, float).copy()
    for t in np.unique(strata):
        m = strata == t
        b[m] -= b[m].mean()
    return b


def _eta(b, a):
    return a[None, :] * (NODES[:, None] - b[None, :])                 # (Q,K)


def posterior(Yh, b, a, sigma):
    """Ability posterior over NODES for each row of Yh (n x K) given item parameters b, a (K,) and prior N(0, sigma^2)."""
    eta = _eta(b, a)
    L1 = log_expit(eta)
    L0 = log_expit(-eta)
    lp = _lw(sigma)[None, :] + Yh @ L1.T + (1.0 - Yh) @ L0.T
    return np.exp(lp - logsumexp(lp, axis=1)[:, None])


def predict(post, b, a):
    """Posterior-predictive P(correct) and P(wrong) for items with parameters b, a: both sums of positive terms."""
    eta = _eta(b, a)
    return post @ expit(eta), post @ expit(-eta)


def metrics(p1, p0, X):
    """Per-cell CE (nats), Brier, and the item-averaged TVD between mean predicted and mean observed correctness."""
    ce = -(X * np.log(p1) + (1 - X) * np.log(p0))
    brier = (p1 - X) ** 2
    tvd = np.abs(p1.mean(0) - X.mean(0)).mean()
    return float(ce.mean()), float(brier.mean()), float(tvd)


def predict_cells(Y_test, A, B, b, a, sigma, strata=None, per_type=False):
    """Posterior-predictive P(correct), P(wrong) and observed X for the cells Y_test[:, B].

    Abilities are fitted on item columns A. per_type=False: one ability per model, sigma scalar. per_type=True:
    one ability per item type (b centred inside each stratum by the caller); sigma is then a dict stratum -> sd.
    """
    X = Y_test[:, B].astype(float)
    if not per_type:
        post = posterior(Y_test[:, A].astype(float), b[A], a[A], sigma)
        p1, p0 = predict(post, b[B], a[B])
    else:
        p1 = np.empty_like(X)
        p0 = np.empty_like(X)
        for t in np.unique(strata):
            At = A[strata[A] == t]
            Bm = strata[B] == t
            Bt = B[Bm]
            sg = sigma[t] if isinstance(sigma, dict) else sigma
            post = posterior(Y_test[:, At].astype(float), b[At], a[At], sg)
            q1, q0 = predict(post, b[Bt], a[Bt])
            p1[:, Bm] = q1
            p0[:, Bm] = q0
    return p1, p0, X


def score_models(Y_test, A, B, b, a, sigma, strata=None, per_type=False):
    p1, p0, X = predict_cells(Y_test, A, B, b, a, sigma, strata, per_type)
    return metrics(p1, p0, X)


def item_halves(strata, rng):
    """Random split of the items inside every item type into two halves of equal size (A, B)."""
    A, B = [], []
    for t in np.unique(strata):
        idx = np.flatnonzero(strata == t)
        perm = rng.permutation(idx)
        h = len(perm) // 2
        A.extend(perm[:h].tolist())
        B.extend(perm[h:2 * h].tolist())
    return np.array(sorted(A)), np.array(sorted(B))


# ---------------------------------------------------------------- tests of invariance

def _mh_chi2(y, grp, strata_bins):
    """Mantel-Haenszel continuity-corrected chi-square for every item. y (n,J) 0/1; grp (n,) 0/1; bins (n,) int."""
    n, J = y.shape
    num = np.zeros(J)
    var = np.zeros(J)
    exp_sum = np.zeros(J)
    for k in np.unique(strata_bins):
        m = strata_bins == k
        g = grp[m]
        n1 = (g == 1).sum()
        n0 = (g == 0).sum()
        T = n1 + n0
        if n1 == 0 or n0 == 0 or T < 2:
            continue
        yy = y[m]
        m1 = yy.sum(0)                         # right
        m0 = T - m1                            # wrong
        A = yy[g == 1].sum(0)                  # right in group 1
        E = n1 * m1 / T
        V = n1 * n0 * m1 * m0 / (T ** 2 * (T - 1))
        exp_sum += E
        num += A
        var += V
    d = np.abs(num - exp_sum) - 0.5
    chi = np.where(var > 0, np.maximum(d, 0) ** 2 / np.where(var > 0, var, 1), 0.0)
    return chi, stats.chi2.sf(chi, 1)


def _logit_ll(X, y, iters=25):
    """Per-item logistic regression with a tiny ridge, vectorised over items. X (n,p) shared, y (n,J). Returns ll (J,)."""
    n, p = X.shape
    J = y.shape[1]
    beta = np.zeros((J, p))
    ridge = 1e-6
    for _ in range(iters):
        eta = X @ beta.T                                 # (n,J)
        mu = expit(eta)
        W = np.maximum(mu * (1 - mu), 1e-9)
        g = X.T @ (y - mu) - ridge * beta.T              # (p,J)
        H = np.einsum("np,nj,nq->jpq", X, W, X) + ridge * np.eye(p)[None]
        step = np.linalg.solve(H, g.T[:, :, None])[:, :, 0]
        beta = beta + np.clip(step, -5, 5)
        if np.max(np.abs(step)) < 1e-8:
            break
    eta = X @ beta.T
    return (y * log_expit(eta) + (1 - y) * log_expit(-eta)).sum(0)


def lr_dif(y, grp, score):
    """Logistic-regression DIF: LR test (2 df) of group and group x score, per item."""
    s = (score - score.mean()) / (score.std() + 1e-12)
    X0 = np.column_stack([np.ones(len(s)), s])
    X1 = np.column_stack([np.ones(len(s)), s, grp, grp * s])
    ll0 = _logit_ll(X0, y)
    ll1 = _logit_ll(X1, y)
    lr = np.maximum(2 * (ll1 - ll0), 0)
    return lr, stats.chi2.sf(lr, 2)


def dif_suite(Y1, Y2, n_bins=5):
    """MH and LR DIF between group 1 and 2 on the purified total score; returns dict of flag proportions and counts."""
    y = np.vstack([Y1, Y2]).astype(float)
    grp = np.r_[np.zeros(len(Y1)), np.ones(len(Y2))]
    J = y.shape[1]
    keep = np.ones(J, bool)
    out = {}
    for it in range(2):
        score = y[:, keep].sum(1)
        qs = np.quantile(score, np.linspace(0, 1, n_bins + 1)[1:-1])
        bins = np.searchsorted(qs, score, side="right")
        chi, p_mh = _mh_chi2(y, grp, bins)
        _, p_lr = lr_dif(y, grp, score)
        if it == 0:
            keep = ~(p_mh < 0.01)
            if keep.sum() < 10:
                keep = np.ones(J, bool)
    out["mh_prop_p05"] = float(np.mean(p_mh < 0.05))
    out["lr_prop_p05"] = float(np.mean(p_lr < 0.05))
    out["mh_holm"] = int(_holm_count(p_mh))
    out["lr_holm"] = int(_holm_count(p_lr))
    out["n_purified_out"] = int((~keep).sum())
    out["p_mh"] = p_mh
    out["p_lr"] = p_lr
    return out


def _holm_count(p, alpha=0.05):
    o = np.argsort(p)
    m = len(p)
    c = 0
    for k, i in enumerate(o):
        if p[i] <= alpha / (m - k):
            c += 1
        else:
            break
    return c


def andersen_type_lr(Y1, Y2, n_perm_flips=256, rng=None, pair_blocks=None):
    """Marginal-likelihood LR of equal item difficulty in two groups.

    LR = 2 [ ll(b1, s1) + ll(b2, s2) - ll(b common, s1, s2) ] with a seed-block permutation p-value: group labels are
    exchanged within paired seed blocks (pair_blocks: list of (rows_in_Y1, rows_in_Y2) per block); with 8 blocks there are
    256 flips, all enumerated.
    """
    import itertools
    def stat(Ya, Yb):
        f1 = fit_1pl(Ya)
        f2 = fit_1pl(Yb)
        fc = _fit_common(Ya, Yb)
        return 2 * (f1["ll"] + f2["ll"] - fc)
    obs = stat(Y1, Y2)
    K = len(pair_blocks)
    ge = 0
    tot = 0
    for flips in itertools.product([0, 1], repeat=K):
        a_rows, b_rows = [], []
        for f, (r1, r2) in zip(flips, pair_blocks):
            if f:
                a_rows += list(r2); b_rows += list(r1)
            else:
                a_rows += list(r1); b_rows += list(r2)
        # rows are indices into the stacked matrix [Y1; Y2]
        Ys = np.vstack([Y1, Y2])
        Ya, Yb = Ys[a_rows], Ys[b_rows]
        tot += 1
        if stat(Ya, Yb) >= obs - 1e-9:
            ge += 1
    return obs, ge / tot


def _fit_common(Ya, Yb, max_cycles=300, tol=1e-6):
    """Marginal log-likelihood with common b (MAP) and a separate ability sd per group."""
    Y = np.vstack([Ya, Yb]).astype(float)
    na = len(Ya)
    n, J = Y.shape
    ra, rb = Ya.sum(1), Yb.sum(1)
    s = Y.sum(0)
    pm = np.clip(s / n, 0.02, 0.98)
    b = -np.log(pm / (1 - pm))
    sig = [1.0, 1.0]
    tau2 = PRIOR_B_SD ** 2
    th = NODES
    ll_old = -np.inf
    for _ in range(max_cycles):
        S = _softplus(th[:, None] - b[None, :]).sum(1)
        Nq_tot = np.zeros(len(th))
        lse_tot = 0.0
        for gi, (r, sg) in enumerate(((ra, sig[0]), (rb, sig[1]))):
            lp = _lw(sg)[None, :] + np.outer(r, th) - S[None, :]
            lse = logsumexp(lp, axis=1)
            post = np.exp(lp - lse[:, None])
            Ng = post.sum(0)
            Nq_tot += Ng
            lse_tot += lse.sum()
            sig[gi] = float(min(max(np.sqrt(max((Ng * th ** 2).sum() / len(r), 1e-4)), 0.05), 6.0))
        bn = b.copy()
        for _k in range(3):
            p = expit(th[:, None] - bn[None, :])
            g = Nq_tot @ p - s - bn / tau2
            H = -(Nq_tot @ (p * (1 - p))) - 1.0 / tau2
            bn = bn - np.clip(g / H, -2, 2)
        ll = float(lse_tot - (s * bn).sum())
        step = np.max(np.abs(bn - b))
        b = bn
        if step < tol and abs(ll - ll_old) < 1e-9 * max(1.0, abs(ll)):
            break
        ll_old = ll
    return ll
