#!/usr/bin/env python
"""Independent recompute (G2, G3, optional G4a) from PROTOCOL.md section A-C and the saved matrices.
Usage: recompute.py [--g4 | --g4only] [--nsplits N] [--ndraws K] [--procs P]
"""
import sys, json, time, itertools, argparse
import numpy as np
from scipy.stats import rankdata, t as tdist
from scipy.special import expit, logsumexp
from scipy.optimize import brentq

import os
HERE = os.environ.get('E31_DIR', './')   # directory that holds matrices/ (in this repository: ../data/)
SETTINGS = [('D1', 3000, ['0.10', '0.30', '0.50', '0.70', '0.90']),
            ('D2', 3000, ['0.10', '0.20', '0.50', '0.80', '0.90']),
            ('D3', 1000, ['0.10', '0.20', '0.50', '0.80', '0.90'])]
T7 = tdist.ppf(0.975, 7)
NB = 8


def load(ds, c, m):
    d = np.load(f'{HERE}matrices/{ds}_m{m}_c{c}.npz', allow_pickle=True)
    return d


def block_acc(Y):
    """Y: 40 x J -> 8 x J block accuracies (5 widths per block, seed-major)."""
    return Y.reshape(NB, 5, -1).mean(1)


def zrank(v):
    r = rankdata(v, method='average')
    r = r - r.mean()
    n = np.sqrt((r ** 2).sum())
    return r / n if n > 0 else np.full_like(r, np.nan)


# ---------------------------------------------------------------- G2
def avg_stats(A1, A2, blocks, k, mask):
    """A1, A2: 8 x J block accuracies of groups 1, 2. blocks: list of block ids (2k or more).
    Side1 = every k-subset of `blocks`; side2 = every k-subset of the remaining blocks in `blocks`
    (for len(blocks)==2k that is the complement). Returns mean r_x, r_w1, r_w2 over the ordered splits."""
    A1 = A1[:, mask]; A2 = A2[:, mask]
    cache = {}
    def z(g, sub):
        key = (g, sub)
        if key not in cache:
            A = A1 if g == 1 else A2
            cache[key] = zrank(A[list(sub)].mean(0))
        return cache[key]
    rx = []; r1 = []; r2 = []
    for S in itertools.combinations(blocks, k):
        rest = [b for b in blocks if b not in S]
        for S2 in itertools.combinations(rest, k):
            rx.append(z(1, S) @ z(2, S2))
            r1.append(z(1, S) @ z(1, S2))
            r2.append(z(2, S) @ z(2, S2))
    return float(np.mean(rx)), float(np.mean(r1)), float(np.mean(r2)), len(rx)


def derived(rx, r1, r2):
    prod = r1 * r2
    c = float(np.sqrt(prod)) if prod >= 0 else float('nan')
    return dict(r_x=rx, r_w1=r1, r_w2=r2, c=c, D=rx - 0.5 * c if c == c else float('nan'),
                ratio=rx / c if (c == c and c != 0) else float('nan'))


def jack(theta_full, theta_loo):
    th = np.asarray(theta_loo, float)
    n = len(th)
    se = np.sqrt((n - 1) / n * np.sum((th - th.mean()) ** 2))
    return dict(est=float(theta_full), se=float(se), lo=float(theta_full - T7 * se), hi=float(theta_full + T7 * se))


def g2_for_mask(A1, A2, mask):
    rx, r1, r2, n = avg_stats(A1, A2, list(range(8)), 4, mask)
    full = derived(rx, r1, r2); full['n_splits'] = n
    loo = []
    for k in range(8):
        bl = [b for b in range(8) if b != k]
        a, b_, c_, n2 = avg_stats(A1, A2, bl, 3, mask)
        loo.append(derived(a, b_, c_))
    out = dict(full=full, n_loo_splits=n2)
    for q in ['r_x', 'r_w1', 'r_w2', 'c', 'D', 'ratio']:
        out[q] = jack(full[q], [l[q] for l in loo])
    return out


def g2(ds, c, ms):
    lo, hi = load(ds, c, ms[0]), load(ds, c, ms[-1])
    A1, A2 = block_acc(lo['Y']), block_acc(hi['Y'])
    st = lo['strata']
    res = {}
    allm = np.ones(len(st), bool)
    p = g2_for_mask(A1, A2, allm)
    p['G2a_pass'] = bool(p['full']['D'] <= 0 and p['D']['hi'] < 0) if p['full']['c'] == p['full']['c'] else 'not testable'
    res['pooled'] = p
    for s in np.unique(st):
        q = g2_for_mask(A1, A2, st == s)
        if q['full']['c'] != q['full']['c']:
            q['pass'] = 'not testable'
        else:
            q['pass'] = bool(q['r_x']['lo'] > 0 and q['ratio']['hi'] < 0.9)
        res[f'stratum_{int(s)}'] = q
    ps = [res[k]['pass'] for k in res if k.startswith('stratum')]
    res['G2b_pass'] = (all(x is True for x in ps)) if 'not testable' not in ps else 'not testable'
    return res


# ---------------------------------------------------------------- G3
def ss_decomp(A, st):
    """A: G x J item accuracy; st: stratum labels. Returns dict of sums of squares (sums over all G*J cells)."""
    G, J = A.shape
    strata = np.unique(st)
    mu = A.mean()
    m_g = A.mean(1)
    m_s = np.array([A[:, st == s].mean() for s in strata])
    m_gs = np.array([[A[g, st == s].mean() for s in strata] for g in range(G)])
    m_i = A.mean(0)  # mean over groups, per item
    ss = {}
    cell_s = np.zeros(J); cell_gs = np.zeros((G, J)); cell_ms = np.zeros(J)
    for si, s in enumerate(strata):
        cell_s[st == s] = m_s[si]
        for g in range(G):
            cell_gs[g, st == s] = m_gs[g, si]
    ss['SS_s'] = float(G * ((cell_s - mu) ** 2).sum())
    ss['SS_g'] = float(J * ((m_g - mu) ** 2).sum())
    ss['SS_gs'] = float(((cell_gs - m_g[:, None] - cell_s[None, :] + mu) ** 2).sum())
    ss['SS_i(s)'] = float(G * ((m_i - cell_s) ** 2).sum())
    ss['SS_gi(s)'] = float(((A - cell_gs - m_i[None, :] + cell_s[None, :]) ** 2).sum())
    ss['SS_total'] = float(((A - mu) ** 2).sum())
    ss['check_sum'] = ss['SS_s'] + ss['SS_g'] + ss['SS_gs'] + ss['SS_i(s)'] + ss['SS_gi(s)']
    return ss


def g3(ds, c, ms):
    Ys = [load(ds, c, m) for m in ms]
    st = Ys[0]['strata']
    B = np.stack([block_acc(d['Y']) for d in Ys])  # G x 8 x J
    full = ss_decomp(B.mean(1), st)
    loo = [ss_decomp(B[:, [b for b in range(8) if b != k]].mean(1), st) for k in range(8)]
    diff = lambda s: s['SS_gs'] - 2 * s['SS_s']
    ratio = lambda s: s['SS_gi(s)'] / s['SS_i(s)']
    out = dict(full=full)
    out['G3a_diff'] = jack(diff(full), [diff(l) for l in loo])
    out['G3a_pass'] = bool(full['SS_gs'] >= 2 * full['SS_s'] and out['G3a_diff']['lo'] > 0)
    out['G3b_ratio'] = jack(ratio(full), [ratio(l) for l in loo])
    out['G3b_pass'] = bool(out['G3b_ratio']['hi'] < 0.25)
    out['SS_gs_over_SS_s'] = full['SS_gs'] / full['SS_s']
    return out


# ---------------------------------------------------------------- Rasch EM
NODES = np.linspace(-8, 8, 41)


def logsig(x):
    return -np.logaddexp(0.0, -x)


def sd_to_w(sig):
    lw = -NODES ** 2 / (2 * sig ** 2)
    return np.exp(lw - logsumexp(lw))


def fit_rasch(Y, max_cycles=500, tol=1e-6, prior_sd=2.0):
    """Marginal ML (MAP for b) Rasch by EM, 41 nodes -8..8, ability mean 0, sd estimated. Y: M x J (0/1). Returns b (centred), sigma, info."""
    Y = Y.astype(np.float64)
    M, J = Y.shape
    p0 = np.clip(Y.mean(0), 0.02, 0.98)
    b = -np.log(p0 / (1 - p0)) * 0.5   # start (not tuned; any start converges to the same MAP up to tolerance)
    b = b - b.mean()
    sig = 1.0
    prec = 1.0 / prior_sd ** 2
    conv = False
    for cyc in range(1, max_cycles + 1):
        d = NODES[None, :] - b[:, None]            # J x Q
        l1 = logsig(d); l0 = logsig(-d)
        L = Y @ (l1 - l0) + l0.sum(0)[None, :]
        logw = np.log(sd_to_w(sig))
        lp = L + logw[None, :]
        post = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))   # M x Q
        nq = post.sum(0)
        R = Y.T @ post                               # J x Q
        # sigma M-step: match E_w[theta^2] to the expected second moment
        target = float((nq * NODES ** 2).sum() / M)
        f = lambda s: float((sd_to_w(s) * NODES ** 2).sum()) - target
        try:
            sig = brentq(f, 0.05, 60.0) if f(0.05) < 0 < f(60.0) else (0.05 if f(0.05) >= 0 else 60.0)
        except ValueError:
            pass
        bnew = b.copy()
        for _ in range(8):
            p = expit(NODES[None, :] - bnew[:, None])
            grad = (nq[None, :] * p - R).sum(1) - prec * bnew
            hes = (nq[None, :] * p * (1 - p)).sum(1) + prec
            bnew = bnew + grad / hes
        delta = np.abs(bnew - b).max()
        b = bnew
        if delta < tol:
            conv = True
            break
    b = b - b.mean()
    return b, float(sig), dict(cycles=cyc, converged=conv, last_delta=float(delta))


def posterior(Yh, b, sig):
    d = NODES[None, :] - b[:, None]
    l1 = logsig(d); l0 = logsig(-d)
    L = Yh.astype(np.float64) @ (l1 - l0) + l0.sum(0)[None, :]
    lp = L + np.log(sd_to_w(sig))[None, :]
    return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))


def ce_cells(post, bB, Yb):
    """mean CE per model on held-out items; predictive prob = sum_q post*sigmoid(theta-b); complement as sum of positive terms."""
    d = NODES[None, :] - bB[:, None]       # J x Q
    pc = post @ expit(d).T                 # M x J
    pw = post @ expit(-d).T
    ll = np.where(Yb > 0, np.log(pc), np.log(pw))
    return -ll.mean(1)


def one_split(args):
    ds, c, ms, split_i, test_blocks, ndraws, centre_variant = args
    lo, hi = load(ds, c, ms[0]), load(ds, c, ms[-1])
    Ys = {0: lo['Y'], 1: hi['Y']}
    st = lo['strata']
    fit_blocks = [b for b in range(8) if b not in test_blocks]
    rows_fit = np.concatenate([np.arange(5 * b, 5 * b + 5) for b in fit_blocks])
    rows_test = np.concatenate([np.arange(5 * b, 5 * b + 5) for b in test_blocks])
    fits = {}
    for g in (0, 1):
        fits[g] = fit_rasch(Ys[g][rows_fit])
    rng = np.random.default_rng(np.random.SeedSequence([20261211, 31, split_i]))
    strata = np.unique(st)
    out = np.zeros((2, 2, 2, 20))   # test group, [same, other], dir -> accumulate; avg later
    ce = np.zeros((2, 2, 20)); cnt = 0
    for dr in range(ndraws):
        A = []; B = []
        for s in strata:
            idx = np.where(st == s)[0]
            perm = rng.permutation(idx)
            h = len(idx) // 2
            A.append(perm[:h]); B.append(perm[h:])
        A = np.sort(np.concatenate(A)); B = np.sort(np.concatenate(B))
        for (ha, hb) in ((A, B), (B, A)):
            cnt += 1
            for tg in (0, 1):
                Yt = Ys[tg][rows_test]
                for si, src in enumerate((tg, 1 - tg)):   # 0 = same, 1 = other
                    b, sig, _ = fits[src]
                    post = posterior(Yt[:, ha], b[ha], sig)
                    ce[tg, si] += ce_cells(post, b[hb], Yt[:, hb])
    ce /= cnt
    info = {g: fits[g][2] for g in (0, 1)}
    return split_i, test_blocks, ce, info


def g4a(ds, c, ms, nsplits=None, ndraws=5, procs=4):
    from multiprocessing import Pool
    splits = list(itertools.combinations(range(8), 4))   # test side S; fit = complement
    if nsplits is not None:
        rng = np.random.default_rng(np.random.SeedSequence([20261211, 99, 0]))
        sel = np.sort(rng.choice(len(splits), nsplits, replace=False))
        splits = [splits[i] for i in sel]
    tasks = [(ds, c, ms, i, S, ndraws, 0) for i, S in enumerate(splits)]
    with Pool(procs) as p:
        res = p.map(one_split, tasks, chunksize=1)
    # per test block gap
    gap_sum = np.zeros((2, 8)); gap_n = np.zeros(8)   # per test group, per block (model-mean)
    cesame = np.zeros((2, 8)); ceother = np.zeros((2, 8))
    nonconv = 0
    cycles = []
    for si, S, ce, info in res:
        for g in (0, 1):
            nonconv += (not info[g]['converged']); cycles.append(info[g]['cycles'])
        for j, bk in enumerate(S):
            sl = slice(5 * j, 5 * j + 5)   # rows_test order = blocks in S order
            for tg in (0, 1):
                cesame[tg, bk] += ce[tg, 0, sl].mean()
                ceother[tg, bk] += ce[tg, 1, sl].mean()
            gap_n[bk] += 1
    cesame /= gap_n; ceother /= gap_n
    gb_dir = ceother - cesame            # 2 x 8
    gb = gb_dir.mean(0)                  # both directions pooled equally
    n = 8
    mean = gb.mean(); se = gb.std(ddof=1) / np.sqrt(n)
    # exact sign-flip
    signs = np.array(list(itertools.product([1, -1], repeat=8)))
    means = (signs * gb[None, :]).mean(1)
    pval = float((np.abs(means) >= abs(mean) - 1e-15).mean())
    def summ(g):
        m = g.mean(); s = g.std(ddof=1) / np.sqrt(8)
        return dict(mean=float(m), se=float(s), lo=float(m - T7 * s), hi=float(m + T7 * s))
    out = dict(n_splits=len(splits), ndraws=ndraws, g_b=gb.tolist(), mean=float(mean), se=float(se),
               lo=float(mean - T7 * se), hi=float(mean + T7 * se), signflip_p=pval,
               G4a_pass=bool(mean >= 0.05 and mean - T7 * se > 0),
               per_direction={f'test_group_{ms[0] if g == 0 else ms[-1]}': dict(g_b=gb_dir[g].tolist(), **summ(gb_dir[g])) for g in (0, 1)},
               mean_CE_same=float(cesame.mean()), mean_CE_other=float(ceother.mean()),
               nonconverged_fits=int(nonconv), fit_cycles_mean=float(np.mean(cycles)), fit_cycles_max=int(np.max(cycles)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--g4', action='store_true')
    ap.add_argument('--g4only', action='store_true')
    ap.add_argument('--nsplits', type=int, default=None)
    ap.add_argument('--ndraws', type=int, default=5)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--out', default=HERE + 'recompute_results.json')
    a = ap.parse_args()
    t0 = time.time()
    try:
        results = json.load(open(a.out))
    except Exception:
        results = {}
    for ds, c, ms in SETTINGS:
        key = f'{ds}_c{c}'
        results.setdefault(key, {})
        if not a.g4only:
            results[key]['G2'] = g2(ds, c, ms)
            results[key]['G3'] = g3(ds, c, ms)
            print(key, 'G2/G3 done', time.time() - t0, flush=True)
        if a.g4 or a.g4only:
            t1 = time.time()
            results[key]['G4a'] = g4a(ds, c, ms, a.nsplits, a.ndraws, a.procs)
            results[key]['G4a']['seconds'] = time.time() - t1
            print(key, 'G4a', results[key]['G4a']['mean'], results[key]['G4a']['seconds'], flush=True)
        json.dump(results, open(a.out, 'w'), indent=1)
    results['runtime_seconds_last_call'] = time.time() - t0
    json.dump(results, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
