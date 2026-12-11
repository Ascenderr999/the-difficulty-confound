"""Experiment 29 analysis (PROTOCOL Section 4): matched-horizon H4={2^20,2^22,2^24,2^26} data bills T* for cosine vs
constant schedules, batch-size elasticity e_B(cosine, alpha=1) (G1), small-batch steepening Delta_B e_alpha(cosine)
(G2), schedule-invariance equivalence tests at B=128 (G3) and B=16 (G4), zero-shot critical-batch step-law backtest
from B=128 to held-out B=16 under cosine decay (G5), secondary Chinchilla fixed-2^26 cosine comparison, 20,000-draw
stratified cluster bootstrap over the 6 independent (seed, target) blocks, and independent second-fitter checks.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize

HERE = Path(__file__).resolve().parent
E24 = HERE.parent.parent / '24_similarity_alignment_complexity' / 'expt_v1'
for p in (E24, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import analyze24 as A24  # noqa: E402

SCHEDULES = ['constant', 'cosine']
tobit, ci, cens_resid = A24.tobit, A24.ci, A24.cens_resid


def load_config():
    return json.loads((HERE / 'config.json').read_text())


def read_shards(res):
    """Returns dict keyed by (size, block_id, target_id, K, replicate, batch_docs, schedule, T_horizon, arm, alpha,
    lr_multiplier, seed)."""
    sh = {}
    with open(Path(res) / 'runs.csv') as f:
        for r in csv.DictReader(f):
            k = (r['size'], r['block_id'], r['target_id'], int(r['K']), int(r['replicate']), int(r['batch_docs']),
                 r['schedule'], int(r['T_horizon']), r['arm'], float(r['alpha']), float(r['lr_multiplier']),
                 int(r['seed']))
            sh[k] = dict(shard=int(r['shard']), diverged=bool(r['diverged_at']), pts={}, val_pts={})
    with open(Path(res) / 'metrics.csv') as f:
        for r in csv.DictReader(f):
            if r['slice'] != 'all':
                continue
            k = (r['size'], r['block_id'], r['target_id'], int(r['K']), int(r['replicate']), int(r['batch_docs']),
                 r['schedule'], int(r['T_horizon']), r['arm'], float(r['alpha']), float(r['lr_multiplier']),
                 int(r['seed']))
            T = int(r['T'])
            sh[k]['pts'][T] = (T, float(r['learn_bits']), float(r['excess_bits']), float(r['ident_bits']))
            sh[k]['val_pts'][T] = (T, float(r['val_learn_bits']), float(r['val_excess_bits']),
                                   float(r['val_ident_bits']))
    return sh


def build_cell_trajectories(cfg, sh):
    """Assemble primary matched-H4 cell curves ('constant', 'cosine') plus secondary 'cosine_fixed26' on H4 and full9."""
    H4 = [int(x) for x in cfg['grid']['H4_horizons']]
    T_max = H4[-1]
    by_cell_sched = defaultdict(dict)
    meta = {}
    for k, d in sh.items():
        sz, bid, tid, K, rep, B, sched, T_h, arm, alpha, m, seed = k
        ckey = (sz, bid, B, arm, alpha)
        meta[ckey] = dict(size=sz, block_id=bid, target_id=tid, K=K, replicate=rep,
                          batch_docs=B, arm=arm, alpha=alpha, seed=seed)
        by_cell_sched[(ckey, sched)][T_h] = (m, d)

    cells = []
    for (ckey, sched), hmap in sorted(by_cell_sched.items()):
        info = meta[ckey]
        if sched == 'constant':
            m, d = hmap[T_max]
            pts_h4 = [d['pts'][T] for T in H4 if T in d['pts']]
            vpts_h4 = [d['val_pts'][T] for T in H4 if T in d['val_pts']]
            pts_full = sorted(d['pts'].values())
            cells.append(dict(**info, schedule='constant', lr=m, diverged=d['diverged'],
                              pts=pts_h4, val_pts=vpts_h4, pts_full9=pts_full))
        elif sched == 'cosine':
            m = hmap[T_max][0]
            pts_h4, vpts_h4 = [], []
            any_div = False
            for T in H4:
                _, d_h = hmap[T]
                any_div = any_div or d_h['diverged']
                if T in d_h['pts']:
                    pts_h4.append(d_h['pts'][T])
                    vpts_h4.append(d_h['val_pts'][T])
            d_26 = hmap[T_max][1]
            pts_fixed_h4 = [d_26['pts'][T] for T in H4 if T in d_26['pts']]
            pts_fixed_full = sorted(d_26['pts'].values())
            cells.append(dict(**info, schedule='cosine', lr=m, diverged=any_div,
                              pts=pts_h4, val_pts=vpts_h4,
                              pts_fixed26_h4=pts_fixed_h4, div_fixed26=d_26['diverged'],
                              pts_full9=pts_fixed_full))
    return cells


def crossing_curve(pts, eps, T_cap):
    if not pts:
        return math.log(T_cap), 1
    y, st = A24.tstar(pts, eps)
    if st == 1 and pts[-1][0] < T_cap:
        return math.log(T_cap), 1
    return y, st


def tstar_table(cells, eps, T_cap):
    out = []
    for c in cells:
        y_test, st_test = crossing_curve(c['pts'], eps, T_cap)
        y_val, st_val = crossing_curve(c['val_pts'], eps, T_cap)
        y_f9, st_f9 = crossing_curve(c['pts_full9'], eps, T_cap)
        row = dict(
            size=c['size'], block_id=c['block_id'], replicate=c['replicate'], seed=c['seed'],
            target_id=c['target_id'], K=c['K'], batch_docs=c['batch_docs'], schedule=c['schedule'],
            arm=c['arm'], alpha=c['alpha'], lr=c['lr'], diverged=int(c['diverged']),
            lnT=y_test, status=st_test, val_lnT=y_val, val_status=st_val,
            lnT_full9=y_f9, status_full9=st_f9,
        )
        if c['schedule'] == 'cosine':
            yf4, stf4 = crossing_curve(c['pts_fixed26_h4'], eps, T_cap)
            row.update(lnT_fixed26_h4=yf4, status_fixed26_h4=stf4)
        else:
            row.update(lnT_fixed26_h4='', status_fixed26_h4='')
        out.append(row)
    return out


# ---------------------------------------------------------------- designs and fits

def design_batch(rows, single_size=False, field='lnT', st_field='status'):
    lb = np.array([math.log(r['batch_docs']) for r in rows], float)
    lk = np.array([math.log(r['K']) for r in rows], float)
    if single_size:
        cols = [np.ones(len(rows), float), lb, lk]
    else:
        cols = [np.array([r['size'] == 'S' for r in rows], float),
                np.array([r['size'] == 'M' for r in rows], float), lb, lk]
    return (np.column_stack(cols),
            np.array([float(r[field]) for r in rows], float),
            np.array([int(r[st_field]) for r in rows], int))


def design_alpha(rows, single_size=False, field='lnT', st_field='status'):
    la = np.array([math.log(r['alpha']) for r in rows], float)
    lk = np.array([math.log(r['K']) for r in rows], float)
    if single_size:
        cols = [np.ones(len(rows), float), la, lk]
    else:
        cols = [np.array([r['size'] == 'S' for r in rows], float),
                np.array([r['size'] == 'M' for r in rows], float), la, lk]
    return (np.column_stack(cols),
            np.array([float(r[field]) for r in rows], float),
            np.array([int(r[st_field]) for r in rows], int))


def fit_two_term_stratum(alphas, mean_lnT):
    x = np.asarray(alphas, float)
    y = np.asarray(mean_lnT, float)
    fn = lambda p: np.logaddexp(p[0], p[1] - np.log(x)) - y  # noqa: E731
    p0 = np.clip([float(y[x == 1.0][0]) if np.any(x == 1.0) else float(np.min(y)), float(np.min(y)) - 2.0], 0.0, 30.0)
    sol = least_squares(fn, p0, bounds=([0.0, 0.0], [30.0, 30.0]), ftol=1e-14, xtol=1e-14, gtol=1e-14, max_nfev=10000)
    return float(sol.x[0]), float(sol.x[1])


def step_law_backtest(cfg, rows_sched, wt):
    fit_B = int(cfg['analysis']['fit_batch_docs'])
    held_Bs = set(int(b) for b in cfg['analysis']['heldout_batch_docs'])
    acc = defaultdict(lambda: [0.0, 0.0])
    for r in rows_sched:
        if r['batch_docs'] == fit_B:
            w = wt(r)
            if w > 0:
                a = acc[(r['size'], r['K'], r['alpha'])]
                a[0] += w * float(r['lnT'])
                a[1] += w
    strata = sorted({(k[0], k[1]) for k in acc})
    law_params = {}
    for size, K in strata:
        pts = sorted((a, acc[(size, K, a)][0] / acc[(size, K, a)][1])
                     for (sz, kk, a) in acc if sz == size and kk == K and acc[(size, K, a)][1] > 0)
        lp0, lp1 = fit_two_term_stratum([p[0] for p in pts], [p[1] for p in pts])
        law_params[f'{size}|{K}'] = (lp0, lp1)

    held = [r for r in rows_sched if r['batch_docs'] in held_Bs and wt(r) > 0]
    hw = np.array([wt(r) for r in held], float)
    yh = np.array([float(r['lnT']) for r in held], float)
    sth = np.array([int(r['status']) for r in held], int)
    pred_step = np.empty(len(held), float)
    pred_tok = np.empty(len(held), float)
    for idx, r in enumerate(held):
        lp0, lp1 = law_params[f"{r['size']}|{r['K']}"]
        pred_step[idx] = np.logaddexp(lp0 + math.log(r['batch_docs'] / float(fit_B)), lp1 - math.log(r['alpha']))
        pred_tok[idx] = np.logaddexp(lp0, lp1 - math.log(r['alpha']))
    e_step = cens_resid(pred_step, yh, sth)
    e_tok = cens_resid(pred_tok, yh, sth)
    rmse_step = math.sqrt(float(np.sum(hw * e_step * e_step) / np.sum(hw)))
    rmse_tok = math.sqrt(float(np.sum(hw * e_tok * e_tok) / np.sum(hw)))
    red = 1.0 - rmse_step / rmse_tok if rmse_tok > 0 else float('nan')
    return rmse_step, rmse_tok, red, law_params


def stats(cfg, tab, weight=None, starts=None, full=True):
    wt = (lambda r: 1.0) if weight is None else weight
    st0 = starts or {}
    out, fits = {}, {}
    Bs = sorted(int(b) for b in cfg['grid']['batch_docs_list'])
    B_lo, B_hi = min(Bs), max(Bs)

    def fit_tobit(key, X, y, st, rs):
        w = np.array([wt(r) for r in rs], float)
        mask_unc = (st == 0) & (w > 0)
        if int(np.sum(mask_unc)) < X.shape[1] + 1 or np.linalg.matrix_rank(X[mask_unc]) < X.shape[1]:
            raise RuntimeError(f'rank-deficient uncensored Tobit design for {key}')
        b = tobit(X, y, st, w, st0.get(key))
        fits[key] = b
        return b

    for sched in SCHEDULES:
        r_a1 = [r for r in tab if r['schedule'] == sched and r['arm'] == 'none' and wt(r) > 0]
        X, y, st = design_batch(r_a1, single_size=False)
        b = fit_tobit(('eB_a1', sched), X, y, st, r_a1)
        out[f'e_B|alpha1|{sched}'] = float(b[2])
        out[f'e_K|alpha1|{sched}'] = float(b[3])

        for B in Bs:
            rs = [r for r in tab if r['schedule'] == sched and r['batch_docs'] == B and wt(r) > 0]
            X, y, st = design_alpha(rs, single_size=False)
            b = fit_tobit(('ea', sched, B), X, y, st, rs)
            ea, ek = float(-b[2]), float(b[3])
            out[f'e_alpha|{sched}|B{B}'] = ea
            out[f'e_K|{sched}|B{B}'] = ek
            out[f'E|{sched}|B{B}'] = ea / ek if ek > 0 else math.inf

        out[f'delta_B|{sched}'] = out[f'e_alpha|{sched}|B{B_lo}'] - out[f'e_alpha|{sched}|B{B_hi}']

        rows_sc = [r for r in tab if r['schedule'] == sched]
        rmse_step, rmse_tok, red, law_p = step_law_backtest(cfg, rows_sc, wt)
        out[f'rmse_step|{sched}'] = rmse_step
        out[f'rmse_tok|{sched}'] = rmse_tok
        out[f'R_step_vs_tok|{sched}'] = red
        fits[('law_B128', sched)] = law_p

    out['G1'] = out['e_B|alpha1|cosine']
    out['G2'] = out['delta_B|cosine']
    out['G3'] = out['e_alpha|cosine|B128'] - out['e_alpha|constant|B128']
    out['G4'] = out['e_alpha|cosine|B16'] - out['e_alpha|constant|B16']
    out['G5'] = out['R_step_vs_tok|cosine']

    # Paired log-bill shift (cosine minus constant across all 72 matched cells)
    cos_map = {(r['size'], r['block_id'], r['batch_docs'], r['alpha']): (float(r['lnT']), wt(r))
               for r in tab if r['schedule'] == 'cosine'}
    con_map = {(r['size'], r['block_id'], r['batch_docs'], r['alpha']): float(r['lnT'])
               for r in tab if r['schedule'] == 'constant'}
    num_d, den_d = 0.0, 0.0
    for k, (yc, w) in cos_map.items():
        if w > 0 and k in con_map:
            num_d += w * (yc - con_map[k])
            den_d += w
    out['mean_lnT_cosine_minus_constant'] = num_d / den_d if den_d > 0 else float('nan')

    if full:
        # Per-size elasticities
        for sched in SCHEDULES:
            for sz in cfg['grid']['sizes']:
                for B in Bs:
                    rs = [r for r in tab if r['schedule'] == sched and r['size'] == sz and r['batch_docs'] == B]
                    X, y, st = design_alpha(rs, single_size=True)
                    if int(np.sum(st == 0)) >= X.shape[1] + 1 and np.linalg.matrix_rank(X[st == 0]) == X.shape[1]:
                        bz = fit_tobit(('ea_sz', sched, B, sz), X, y, st, rs)
                        out[f'e_alpha|{sched}|B{B}|{sz}'] = float(-bz[1])
                    else:
                        out[f'e_alpha|{sched}|B{B}|{sz}'] = float('nan')
        # Secondary: Chinchilla horizon-mismatch diagnostic (single T=2^26 cosine trajectory read at H4)
        cos_rows = [r for r in tab if r['schedule'] == 'cosine']
        for B in Bs:
            rs = [r for r in cos_rows if r['batch_docs'] == B]
            X, y, st = design_alpha(rs, single_size=False, field='lnT_fixed26_h4', st_field='status_fixed26_h4')
            if int(np.sum(st == 0)) >= X.shape[1] + 1 and np.linalg.matrix_rank(X[st == 0]) == X.shape[1]:
                bf = fit_tobit(('ea_fixed26_h4', B), X, y, st, rs)
                out[f'e_alpha|cosine_fixed26_H4|B{B}'] = float(-bf[2])
                out[f'horizon_match_minus_fixed26|B{B}'] = out[f'e_alpha|cosine|B{B}'] - float(-bf[2])
            else:
                out[f'e_alpha|cosine_fixed26_H4|B{B}'] = float('nan')
                out[f'horizon_match_minus_fixed26|B{B}'] = float('nan')
        # Secondary: full 9-octave constant vs fixed-2^26 cosine
        for sched in SCHEDULES:
            for B in Bs:
                rs = [r for r in tab if r['schedule'] == sched and r['batch_docs'] == B]
                X, y, st = design_alpha(rs, single_size=False, field='lnT_full9', st_field='status_full9')
                if int(np.sum(st == 0)) >= X.shape[1] + 1 and np.linalg.matrix_rank(X[st == 0]) == X.shape[1]:
                    bf9 = fit_tobit(('ea_full9', sched, B), X, y, st, rs)
                    label = 'constant_full9' if sched == 'constant' else 'cosine_fixed26_full9'
                    out[f'e_alpha|{label}|B{B}'] = float(-bf9[2])
    return out, fits


def _boot_job(args):
    cfg, tab, draws, blocks_by_K, rng_seed, starts = args
    rng = np.random.default_rng(rng_seed)
    starts_tobit = {k: v for k, v in starts.items() if k[0] != 'law_B128'}
    res = []
    for _ in range(draws):
        bc = {}
        for K, bids in blocks_by_K.items():
            for b, n in zip(*np.unique(rng.choice(bids, len(bids)), return_counts=True)):
                bc[b] = n
        wt = lambda r, _bc=bc: float(_bc.get(r['block_id'], 0))  # noqa: E731
        try:
            res.append(stats(cfg, tab, wt, starts_tobit, full=False)[0])
        except Exception as e:
            res.append({'error': repr(e)})
    return res


def evaluate_gates(cfg, point, boot, per_rep):
    ac = cfg['analysis']
    B = [b for b in boot if 'error' not in b]
    get = lambda k: [b[k] for b in B]  # noqa: E731
    ea_cos128_ci = ci(get('e_alpha|cosine|B128'))
    g = {}

    def record(name, claim, sup_cond, not_sup_cond):
        val = point[name]
        c95 = ci(get(name))
        ps = [p[name] for p in per_rep]
        sup = bool(sup_cond(val, c95, ps))
        nsup = bool(not_sup_cond(val, c95, ps))
        assert not (sup and nsup), f'gate {name} both SUPPORTED and NOT_SUPPORTED!'
        verdict = 'SUPPORTED' if sup else ('NOT_SUPPORTED' if nsup else 'NOT_ESTABLISHED')
        g[name] = dict(claim=claim, value=val, ci95=c95, per_replicate=ps, verdict=verdict)

    record(
        'G1',
        'all-target data bill scales up with batch size under cosine decay: e_B(cosine, alpha=1) > 0.25',
        lambda v, c, ps: v > ac['g1_min_eB'] and c[0] > 0.0 and all(x > 0.0 for x in ps),
        lambda v, c, ps: v <= ac['g1_falsified_max_eB'] and c[1] < ac['g1_min_eB'] and all(x < ac['g1_min_eB'] for x in ps),
    )
    record(
        'G2',
        'target-share elasticity rises at small batch under cosine decay: e_alpha(cosine, B=16) - e_alpha(cosine, B=128) >= 0.10',
        lambda v, c, ps: v >= ac['g2_min_delta'] and c[0] > 0.0 and all(x > 0.0 for x in ps),
        lambda v, c, ps: v < ac['g2_falsified_max_est'] and c[1] < ac['g2_falsified_max_ci'] and all(x < ac['g2_falsified_max_ci'] for x in ps),
    )
    record(
        'G3',
        'B=128 dilution elasticity is schedule-invariant within (-0.15, +0.15): e_alpha(cosine, 128) - e_alpha(constant, 128)',
        lambda v, c, ps: (abs(v) <= ac['g3_equiv_est_max'] and c[0] > -ac['g3_equiv_ci_bound']
                          and c[1] < ac['g3_equiv_ci_bound'] and ea_cos128_ci[1] < ac['g3_max_ea_cos128_ci']),
        lambda v, c, ps: (abs(v) >= ac['g3_equiv_ci_bound'] and (c[0] > 0.0 or c[1] < 0.0)
                          and all((x > 0.0 if v > 0 else x < 0.0) for x in ps)),
    )
    record(
        'G4',
        'B=16 dilution elasticity is schedule-invariant within (-0.15, +0.15): e_alpha(cosine, 16) - e_alpha(constant, 16)',
        lambda v, c, ps: (abs(v) <= ac['g4_equiv_est_max'] and c[0] > -ac['g4_equiv_ci_bound']
                          and c[1] < ac['g4_equiv_ci_bound']),
        lambda v, c, ps: (abs(v) >= ac['g4_equiv_ci_bound'] and (c[0] > 0.0 or c[1] < 0.0)
                          and all((x > 0.0 if v > 0 else x < 0.0) for x in ps)),
    )
    record(
        'G5',
        'zero-shot critical-batch step law under cosine decay beats token-floor law on held-out B=16 by >= 0.20',
        lambda v, c, ps: v >= ac['g5_min_reduction'] and c[0] > 0.0 and all(x > 0.0 for x in ps),
        lambda v, c, ps: v <= 0.0 and c[1] < ac['g5_falsified_max_ci'] and all(x < ac['g5_falsified_max_ci'] for x in ps),
    )

    g['intervals'] = {k: ci(get(k)) for k in B[0] if k not in g} if B else {}
    g['bootstrap'] = dict(draws=len(boot), degenerate=len(boot) - len(B))
    return g


def blocks_by_level(tab):
    lv = defaultdict(set)
    for r in tab:
        lv[int(r['K'])].add(r['block_id'])
    return {k: sorted(v) for k, v in lv.items()}


def full_analysis(cfg, tab, draws, workers, rng_seed):
    point, fits = stats(cfg, tab)
    reps = sorted({int(r['replicate']) for r in tab})
    starts_tobit = {k: v for k, v in fits.items() if k[0] != 'law_B128'}
    per_rep = [stats(cfg, [r for r in tab if int(r['replicate']) == rp], starts=starts_tobit, full=False)[0]
               for rp in reps]
    b_by_k = blocks_by_level(tab)
    chunks = max(1, workers)
    sizes = [draws // chunks + (1 if i < draws % chunks else 0) for i in range(chunks)]
    jobs = [(cfg, tab, n, b_by_k, [rng_seed, i], fits) for i, n in enumerate(sizes) if n]
    if workers > 1:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(workers) as ex:
            boot = [b for part in ex.map(_boot_job, jobs) for b in part]
    else:
        boot = [b for j in jobs for b in _boot_job(j)]
    return point, fits, per_rep, boot, evaluate_gates(cfg, point, boot, per_rep)


def independent_check(cfg, tab, fits, tol):
    """Independent L-BFGS-B refit from zero for all Tobit models and Nelder-Mead refit for all (T0, T1) strata."""
    worst, bad = 0.0, []
    fit_B = int(cfg['analysis']['fit_batch_docs'])

    for key, b in fits.items():
        if key[0] == 'law_B128':
            sched = key[1]
            for sk, (lp0, lp1) in b.items():
                sz, K = sk.split('|')
                K = int(K)
                pts = {}
                for a in sorted(cfg['grid']['alphas']):
                    vals = [float(r['lnT']) for r in tab if r['schedule'] == sched and r['size'] == sz
                            and int(r['K']) == K and int(r['batch_docs']) == fit_B and float(r['alpha']) == a]
                    pts[a] = float(np.mean(vals))
                xs = np.array(sorted(pts), float)
                ys = np.array([pts[a] for a in xs], float)
                obj = lambda p: float(np.sum((np.logaddexp(p[0], p[1] - np.log(xs)) - ys) ** 2))  # noqa: E731
                r2 = minimize(obj, np.array([15.0, 14.0]), method='Nelder-Mead', bounds=[(0.0, 30.0), (0.0, 30.0)],
                              options=dict(xatol=1e-12, fatol=1e-14, maxiter=20000))
                rel = float(np.max(np.abs(r2.x - np.array([lp0, lp1])) / np.maximum(np.abs([lp0, lp1]), 1e-3)))
                worst = max(worst, rel)
                if rel > tol:
                    bad.append(dict(fit=f'law_B128|{sched}|{sk}', rel=rel))
            continue

        if key[0] == 'eB_a1':
            rs = [r for r in tab if r['schedule'] == key[1] and r['arm'] == 'none']
            X, y, st = design_batch(rs, single_size=False)
        elif key[0] == 'ea':
            rs = [r for r in tab if r['schedule'] == key[1] and int(r['batch_docs']) == key[2]]
            X, y, st = design_alpha(rs, single_size=False)
        elif key[0] == 'ea_sz':
            rs = [r for r in tab if r['schedule'] == key[1] and int(r['batch_docs']) == key[2] and r['size'] == key[3]]
            X, y, st = design_alpha(rs, single_size=True)
        elif key[0] == 'ea_fixed26_h4':
            rs = [r for r in tab if r['schedule'] == 'cosine' and int(r['batch_docs']) == key[1]]
            X, y, st = design_alpha(rs, single_size=False, field='lnT_fixed26_h4', st_field='status_fixed26_h4')
        elif key[0] == 'ea_full9':
            rs = [r for r in tab if r['schedule'] == key[1] and int(r['batch_docs']) == key[2]]
            X, y, st = design_alpha(rs, single_size=False, field='lnT_full9', st_field='status_full9')
        else:
            continue

        b2 = minimize(A24._nll, np.r_[np.zeros(X.shape[1]), 0.0], args=(X, y, st, np.ones(len(y))),
                      method='L-BFGS-B', options=dict(ftol=1e-15, gtol=1e-10, maxiter=20000)).x
        rel = float(np.max(np.abs(b2[:-1] - b[:-1]) / np.maximum(np.abs(b[:-1]), 1e-3)))
        worst = max(worst, rel)
        if rel > tol:
            bad.append(dict(fit=str(key), rel=rel))
    return dict(agree=not bad, worst_relative=worst, disagreements=bad)


def censoring_summary(tab):
    by_sched = {}
    by_cell = {}
    for sched in SCHEDULES:
        rs = [r for r in tab if r['schedule'] == sched]
        n = len(rs)
        rc = sum(int(r['status']) == 1 for r in rs)
        lc = sum(int(r['status']) == -1 for r in rs)
        rc_k32_a005 = sum(int(r['status']) == 1 for r in rs if int(r['K']) == 32 and float(r['alpha']) == 0.05)
        n_k32_a005 = sum(1 for r in rs if int(r['K']) == 32 and float(r['alpha']) == 0.05)
        by_sched[sched] = dict(
            n_cells=n,
            uncensored=n - rc - lc,
            right_censored=rc,
            right_censored_rate=round(rc / max(n, 1), 4),
            left_censored=lc,
            left_censored_rate=round(lc / max(n, 1), 4),
            k32_alpha005_right_censored=rc_k32_a005,
            k32_alpha005_n=n_k32_a005,
        )
    for r in tab:
        key = f"{r['schedule']}|{r['size']}|K{r['K']}|B{r['batch_docs']}|a{r['alpha']}"
        c = by_cell.setdefault(key, [0, 0, 0])
        c[{0: 0, 1: 1, -1: 2}[int(r['status'])]] += 1
    tot = len(tab)
    tot_rc = sum(int(r['status']) == 1 for r in tab)
    tot_lc = sum(int(r['status']) == -1 for r in tab)
    return dict(
        overall=dict(
            n_cells=tot, right_censored=tot_rc, right_censored_rate=round(tot_rc / max(tot, 1), 4),
            left_censored=tot_lc, left_censored_rate=round(tot_lc / max(tot, 1), 4),
        ),
        by_schedule=by_sched,
        by_cell=by_cell,
    )


def reported(cfg, cells, tab, fits):
    T_cap = int(cfg['grid']['H4_horizons'][-1])
    rep = dict(
        law_B128_params={
            sched: {k: dict(T0_tokens=math.exp(v[0]), T1_tokens=math.exp(v[1]),
                            T0_share_alpha1=math.exp(v[0]) / (math.exp(v[0]) + math.exp(v[1])))
                    for k, v in sorted(fits[('law_B128', sched)].items())}
            for sched in SCHEDULES
        },
        censoring=censoring_summary(tab),
        diverged_cells=sorted(
            f"{r['schedule']}|{r['size']}|{r['block_id']}|B{r['batch_docs']}|a{r['alpha']}"
            for r in tab if int(r['diverged'])
        ),
        independent_fit=independent_check(cfg, tab, fits, cfg['analysis']['independent_fit_tol']),
    )
    for eps in cfg['analysis']['eps_secondary']:
        try:
            p, _ = stats(cfg, tstar_table(cells, eps, T_cap), full=False)
            rep[f'eps_{eps}'] = p
        except Exception as e:
            rep[f'eps_{eps}'] = {'error': repr(e)}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=str(HERE / 'results'))
    ap.add_argument('--draws', type=int, default=None)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    cfg = load_config()
    res = Path(a.results)
    sh = read_shards(res)
    cells = build_cell_trajectories(cfg, sh)
    T_cap = int(cfg['grid']['H4_horizons'][-1])
    tab = tstar_table(cells, cfg['analysis']['eps_star'], T_cap)
    with open(res / 'tstar.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, list(tab[0]))
        w.writeheader()
        w.writerows(tab)
    draws = a.draws or cfg['analysis']['bootstrap_draws']
    point, fits, per_rep, boot, g = full_analysis(
        cfg, tab, draws, a.workers, cfg['analysis']['analysis_seed']
    )
    rep = reported(cfg, cells, tab, fits)
    verdicts = {k: v['verdict'] for k, v in g.items() if isinstance(v, dict) and 'verdict' in v}
    (res / 'gates.json').write_text(json.dumps(
        dict(eps_star=cfg['analysis']['eps_star'], verdicts=verdicts, detail=g), indent=1, default=float
    ))
    (res / 'analysis.json').write_text(json.dumps(
        dict(point=point, per_replicate=per_rep, gates=g, reported=rep, n_cells=len(tab), n_shards=len(sh)),
        indent=1, default=float
    ))
    for k, v in sorted(verdicts.items()):
        print(k, v)
    print('independent fitter', 'AGREE' if rep['independent_fit']['agree'] else 'DISAGREE')


if __name__ == '__main__':
    main()
