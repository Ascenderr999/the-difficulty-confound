"""Deterministic tests for Experiment 31 (run: python3 -m pytest tests -q from the experiment's code folder)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.special import logsumexp, expit

import irt_core as ic
import gates as G


def sim_rasch(n, J, seed, sd_b=1.0):
    r = np.random.default_rng(seed)
    b = r.normal(0, sd_b, J)
    th = r.normal(0, 1, n)
    Y = (r.random((n, J)) < expit(th[:, None] - b[None, :])).astype(float)
    return Y, b


def marginal_penalised(Y, b, sigma, la=None):
    """Marginal log-likelihood plus the log priors, ability integrated over the 41 nodes (same objective the EM maximises)."""
    th = ic.NODES
    a = np.ones(Y.shape[1]) if la is None else np.exp(la)
    lw = ic._lw(sigma)
    eta = a[None, :] * (th[:, None] - b[None, :])                        # (Q,J)
    ll_q = -(np.logaddexp(0, eta)).sum(1)                                # sum_j log(1 - p) part, (Q,)
    lp = lw[None, :] + (Y @ a)[:, None] * th[None, :] + ll_q[None, :]
    # y*eta - softplus(eta) = y*a*th - y*a*b - softplus(eta): the - y a b term is theta-free
    ll = logsumexp(lp, axis=1).sum() - (Y * (a * b)[None, :]).sum()
    pen = -(b ** 2).sum() / (2 * ic.PRIOR_B_SD ** 2)
    if la is not None:
        pen += -(la ** 2).sum() / (2 * ic.PRIOR_LOGA_SD ** 2)
    return ll + pen


def test_h1_order_on_simulated_complete_matrix():
    Y, _ = sim_rasch(60, 120, 1)
    f = ic.fit_1pl(Y)
    assert f["converged"]
    h = G.h1_check(Y, f)
    assert h["order_ok"]
    assert h["max_b_spread_within_equal_score"] < 1e-6


def test_parameter_recovery_well_specified():
    Y, b = sim_rasch(600, 80, 2)
    f = ic.fit_1pl(Y)
    bc = b - b.mean()
    assert np.corrcoef(f["b"], bc)[0, 1] > 0.97
    assert abs(np.polyfit(bc, f["b"], 1)[0] - 1.0) < 0.12
    assert abs(f["sigma"] - 1.0) < 0.15


def test_rasch_gradient_zero_at_fit_and_matches_finite_differences():
    Y, _ = sim_rasch(40, 30, 3)
    f = ic.fit_1pl(Y, tol=1e-10, max_cycles=2000)
    b, s = f["b_raw"], f["sigma"]
    eps = 1e-5
    g_fd = np.zeros_like(b)
    for j in range(len(b)):
        bp, bm = b.copy(), b.copy()
        bp[j] += eps
        bm[j] -= eps
        g_fd[j] = (marginal_penalised(Y, bp, s) - marginal_penalised(Y, bm, s)) / (2 * eps)
    assert np.max(np.abs(g_fd)) < 5e-4
    # a perturbed point has a clearly non-zero finite-difference gradient (the check can fail)
    b2 = b + 0.3
    g2 = (marginal_penalised(Y, b2 + np.eye(len(b))[0] * eps, s) - marginal_penalised(Y, b2 - np.eye(len(b))[0] * eps, s)) / (2 * eps)
    assert abs(g2) > 1e-2


def test_2pl_gradient_zero_at_fit():
    Y, _ = sim_rasch(60, 25, 4)
    f = ic.fit_2pl(Y, tol=1e-9, max_cycles=2000)
    b, la = f["b_raw"], np.log(f["a"])
    eps = 1e-5
    worst = 0.0
    for j in range(len(b)):
        for which in (0, 1):
            bp, bm, lp_, lm = b.copy(), b.copy(), la.copy(), la.copy()
            if which == 0:
                bp[j] += eps; bm[j] -= eps
            else:
                lp_[j] += eps; lm[j] -= eps
            g = (marginal_penalised(Y, bp, 1.0, lp_) - marginal_penalised(Y, bm, 1.0, lm)) / (2 * eps)
            worst = max(worst, abs(g))
    assert worst < 5e-3


def test_byte_identical_reruns():
    Y, _ = sim_rasch(40, 50, 5)
    f1, f2 = ic.fit_1pl(Y), ic.fit_1pl(Y)
    assert f1["b"].tobytes() == f2["b"].tobytes()
    import sim
    cell = sim.make_cell(gamma=1.0, n=24, strata=(30, 30))
    r1 = sim.one_replicate(cell, 3, do_dif=False)
    r2 = sim.one_replicate(cell, 3, do_dif=False)
    assert repr(sorted(r1.items())) == repr(sorted(r2.items()))


def test_g4_not_testable_instead_of_nan_when_gap_is_zero():
    K = 8
    recs = [{"S": (0, 1, 2, 3), "blocks": {k: {b: np.array([0.5, 0.2, 0.1]) for b in (0, 1, 2, 3)} for k in ("same", "other", "stratum")}},
            {"S": (4, 5, 6, 7), "blocks": {k: {b: np.array([0.5, 0.2, 0.1]) for b in (4, 5, 6, 7)} for k in ("same", "other", "stratum")}}]
    r = G.g4_from_recs(recs)
    assert r["G4a"]["pass"] is False and r["G4b"]["pass"] is False
