"""Experiment 29 replay and statistical verification (PROTOCOL Section 6). Prints PASS or exits 1 on failure."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import concepts29 as C  # noqa: E402
import hmm as H  # noqa: E402
import run29 as R  # noqa: E402


class Fail(Exception):
    pass


def need(c, msg):
    if not c:
        raise Fail(msg)


def verify_shard(cfg, out, i, prep, allow_cpu=False, delete=True, kind='shard'):
    import torch
    import gpu_arm as G
    import model as M

    t0 = time.time()
    sub = {'shard': 'shards', 'smoke': 'smoke/shards', 'pilot': 'pilot/shards'}[kind]
    d = Path(out) / sub / f'{i:05d}'
    need((d / 'DONE').exists(), f'{kind} {i} is not DONE')
    if (d / 'VERIFIED').exists():
        print(f'{kind} {i} already VERIFIED', flush=True)
        return
    done = json.loads((d / 'DONE').read_text())
    T_max = int(cfg['grid']['H4_horizons'][-1])
    keep = {T_max} if kind == 'shard' else set()
    for f, h in done['files'].items():
        if not (d / f).exists():
            need(f.startswith('checkpoints/') and int(f.rsplit('T_', 1)[1].split('.')[0]) not in keep,
                 f'{f} is missing')
            continue
        need(C.sha256_file(d / f) == h, f'{f} does not match DONE')

    rec = json.loads((d / 'run.json').read_text())
    need(rec['runtime']['sources'] == R.sources_sha(), 'sources changed since the run executed')
    need(rec['prep_sha256'] == C.prep_hashes(prep), 'prep differs from the run')
    tasks, refs, _ = R.load_prep(prep)
    if kind == 'smoke':
        expected_job = R.smoke_jobs(cfg, tasks)[i]
    elif kind == 'pilot':
        expected_job = R.pilot_job(cfg, tasks, i)
    else:
        sel = R.load_pilot_selection(out)
        expected_job = R.gated_jobs(cfg, tasks, sel['lr_selected'])[i]
    need(expected_job == rec['job'], f'job map differs: {expected_job} vs {rec["job"]}')
    lr_peak = R.job_lr(cfg, expected_job)
    need(abs(rec['lr'] - lr_peak) < 1e-15, 'peak learning rate differs')

    # Verify exact LR schedule endpoints
    ls = rec['lr_schedule']
    S_tot = expected_job['T_horizon'] // (int(cfg['concepts']['doc_len']) * int(expected_job['batch_docs']))
    need(ls['S_total'] == S_tot, f'S_total mismatch: {ls["S_total"]} vs {S_tot}')
    exp_first = lr_peak * R.lr_mult_at_step(cfg, expected_job['schedule'], 0, S_tot)
    exp_last = lr_peak * R.lr_mult_at_step(cfg, expected_job['schedule'], S_tot - 1, S_tot)
    need(abs(ls['lr_first'] - exp_first) < 1e-15, 'lr_first mismatch')
    need(abs(ls['lr_final'] - exp_last) < 1e-15, 'lr_final mismatch')
    if expected_job['schedule'] == 'cosine':
        need(abs(exp_last - 0.10 * lr_peak) < 1e-14, f'cosine final LR {exp_last} != 0.10 * {lr_peak}')
    else:
        need(abs(exp_last - lr_peak) < 1e-14, f'constant final LR {exp_last} != {lr_peak}')
    if rec['finite'] and rec['steps_run'] == S_tot:
        need(abs(ls['lr_applied_first'] - exp_first) < 1e-14, 'applied first LR mismatch')
        need(abs(ls['lr_applied_last'] - exp_last) < 1e-14, 'applied final LR mismatch')

    L = int(cfg['concepts']['doc_len'])
    args, cids, target, pool = R.stream_inputs(cfg, tasks, expected_job, rec['n_docs'])
    need([p['task_id'] for p in pool] == rec['pool'], 'pool differs')
    workers = int(cfg['model']['data_workers'])
    st = R.ChunkedStream(workers, args, rec['steps_run'], chunk_steps=int(cfg['model'].get('chunk_steps', 256)))
    sha = hashlib.sha256()
    try:
        for _ in range(rec['steps_run']):
            sha.update(st.get().tobytes())
    finally:
        st.close()
    need(sha.hexdigest() == rec['stream_sha256'], 'training stream hash differs')

    counts = {str(T): {str(int(c)): int((cids[:T // L] == c).sum()) for c in np.unique(cids[:T // L])}
              for T in rec['T_done']}
    need(counts == rec['counts'], 'document counts differ')
    need(rec['finite'] == (rec['diverged_at'] is None), 'divergence record inconsistent')
    if rec['finite']:
        need(rec['T_done'] == rec['T_checkpoints'], 'a finite run missed checkpoints')

    device, hw = G.device_or_die(allow_cpu)
    V = int(cfg['concepts']['V_model_tokens'])
    eval_batch = int(cfg['model']['eval_batch_docs'])
    docs_test, oc_test = refs['docs'][expected_job['target_id']], refs['oracle'][expected_job['target_id']]
    docs_val, oc_val = refs['val_docs'][expected_job['target_id']], refs['val_oracle'][expected_job['target_id']]
    rows = {(r['T'], r['slice']): r for r in rec['rows']}
    curves = {p['T']: (np.array(p['model']), np.array(p['val_model'])) for p in rec['per_position']}

    worst = 0.0
    replayed = []
    for T in rec['T_done']:
        ck = d / 'checkpoints' / rec['run'] / f'T_{T}.npz'
        if not ck.exists():
            continue
        replayed.append(T)
        m = M.load_npz(M.build_model(R.model_config(cfg, expected_job['size'])), ck)
        cl_t = G.code_lengths(m, docs_test, V, device, batch=eval_batch)
        cl_v = G.code_lengths(m, docs_val, V, device, batch=eval_batch)
        for s in R.SLICES:
            lo, hi = cfg['eval']['slices'][s]
            sm = np.zeros(L, bool)
            sm[lo - 1:hi] = True
            r = rows[(T, s)]
            worst = max(
                worst,
                abs(float(cl_t[:, sm].mean()) - r['model_bits']),
                abs(float(cl_t[:, sm].mean() - oc_test[:, sm].mean()) - r['excess_bits']),
                abs(float(cl_v[:, sm].mean()) - r['val_model_bits']),
                abs(float(cl_v[:, sm].mean() - oc_val[:, sm].mean()) - r['val_excess_bits']),
            )
        worst = max(
            worst,
            float(np.max(np.abs(cl_t.mean(0) - curves[T][0]))),
            float(np.max(np.abs(cl_v.mean(0) - curves[T][1]))),
        )
        del m
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    need(worst < cfg['analysis']['verify_tol_bits'], f'checkpoint replay differs by {worst} bits')
    need(len(replayed) == len(rec['T_done']), 'a checkpoint was missing before its first replay')

    removed = []
    if delete:
        last = rec['T_done'][-1] if rec['T_done'] else None
        for T in rec['T_done']:
            p = d / 'checkpoints' / rec['run'] / f'T_{T}.npz'
            keep_this = (T in keep and T == last) or (not rec['finite'] and T == last)
            if not keep_this and p.exists():
                p.unlink()
                removed.append(f'checkpoints/{rec["run"]}/T_{T}.npz')

    R.R13.atomic_write_text(d / 'VERIFIED', json.dumps(dict(
        result='PASS', kind=kind, index=i, run=rec['run'], max_abs_diff_bits=worst,
        done_sha256=C.sha256_file(d / 'DONE'), replay_hardware=hw, replayed=replayed,
        removed_after_replay=removed, seconds=round(time.time() - t0, 1),
        date=time.strftime('%m-%d-%Y %H:%M:%S'),
    ), indent=1))
    print(f'PASS {kind} {i} (max abs diff {worst:.2e} bits, {time.time() - t0:.1f}s)', flush=True)


def _logspace_job(args):
    defs, cid, pool_cids, docs_t, docs_v, alphas = args
    cm = {int(k): H.from_json(v) for k, v in defs.items()}
    own_t = H.forward_logspace(cm[cid], docs_t)
    own_v = H.forward_logspace(cm[cid], docs_v)
    ln2 = math.log(2.0)

    def mix_for(own, docs):
        codes = [own] + [H.forward_logspace(cm[x], docs) for x in pool_cids]
        out = {}
        for a in alphas:
            prior = C.prior_for(a, len(pool_cids))
            tot = np.stack([math.log(w) - np.cumsum(c, 1) * ln2 for c, w in zip(codes, prior)])
            mx = tot.max(0)
            lt = mx + np.log(np.exp(tot - mx).sum(0))
            o = np.empty_like(lt)
            o[:, 0] = -lt[:, 0] / ln2
            o[:, 1:] = -(lt[:, 1:] - lt[:, :-1]) / ln2
            out[f'disjoint|{a:.2f}'] = o
        return out

    return cid, own_t, own_v, mix_for(own_t, docs_t), mix_for(own_v, docs_v)


def verify_merged(cfg, res, workers):
    import analyze29 as A

    res = Path(res)
    t0 = time.time()
    man = json.loads((res / 'manifest.json').read_text())
    need(man['sources'] == R.sources_sha(), 'sources changed since shards ran')

    tasks = json.loads((res / 'tasks.json').read_text())
    regen, _ = C.build_all(cfg, log=lambda m: None)
    need(len(regen) == len(tasks), 'concept count differs')
    ev = cfg['eval']
    L = cfg['concepts']['doc_len']
    for t, g in zip(tasks, regen):
        h = H.from_json(t['definition'])
        need(H.same(h, H.from_json(g['definition'])) and t['task_id'] == g['task_id'] and t['cid'] == g['cid'],
             f'{t["task_id"]} differs')
        need(H.process_rank(h)[0] == t['K'] == t['process_rank'], f'rank not certified: {t["task_id"]}')
        nd_t = ev['distractor_eval_docs'] if t['role'] == 'distractor' else ev['eval_docs_per_target']
        dd_t = np.load(res / 'data' / f"{t['task_id']}_test.npz")['docs'].astype(np.int64)
        need(np.array_equal(dd_t, C.sample_eval_docs(ev['eval_seed'], h, t['cid'], nd_t, L)),
             f'test docs differ {t["task_id"]}')
        if t['role'] != 'distractor':
            dd_v = np.load(res / 'data' / f"{t['task_id']}_val.npz")['docs'].astype(np.int64)
            need(np.array_equal(dd_v, C.sample_eval_docs(ev['val_seed'], h, t['cid'], ev['val_docs_per_target'], L)),
                 f'val docs differ {t["task_id"]}')

    o, mx = np.load(res / 'oracle.npz'), np.load(res / 'mixture.npz')
    vo, vmx = np.load(res / 'val_oracle.npz'), np.load(res / 'val_mixture.npz')
    defs = {str(t['cid']): t['definition'] for t in tasks}
    byc = {t['cid']: t for t in tasks}
    worst = 0.0
    jobs = []
    alphas = C.all_alphas(cfg)
    for t in tasks:
        dd_t = np.load(res / 'data' / f"{t['task_id']}_test.npz")['docs'].astype(np.int64)
        if t['role'] == 'distractor':
            worst = max(worst, float(np.max(np.abs(H.forward_logspace(H.from_json(t['definition']), dd_t)
                                                   - o[t['task_id']]))))
            continue
        dd_v = np.load(res / 'data' / f"{t['task_id']}_val.npz")['docs'].astype(np.int64)
        pc = [p['cid'] for p in C.pool_of(tasks, t['task_id'])]
        jobs.append((defs, t['cid'], pc, dd_t, dd_v, alphas))
    with cf.ProcessPoolExecutor(workers) as ex:
        for cid, own_t, own_v, mix_t, mix_v in ex.map(_logspace_job, jobs):
            tid = byc[cid]['task_id']
            worst = max(worst, float(np.max(np.abs(own_t - o[tid]))), float(np.max(np.abs(own_v - vo[tid]))))
            for k in mix_t:
                worst = max(worst, float(np.max(np.abs(mix_t[k] - mx[f'{tid}|{k}']))),
                            float(np.max(np.abs(mix_v[k] - vmx[f'{tid}|{k}']))))
    need(worst < cfg['analysis']['verify_tol_bits'], f'oracle/mixture logspace diff {worst}')

    sh = json.loads((res / 'shards.json').read_text())
    expected_jobs = R.gated_jobs(cfg, tasks, man['pilot_selection'])
    need(len(sh) == len(expected_jobs), f'{len(sh)} shards merged vs {len(expected_jobs)} expected')
    for s in sh:
        v = s['verified']
        need(v is not None and v['result'] == 'PASS' and v['done_sha256'] == s['done_sha256'],
             f'shard {s["shard"]} lacks matching VERIFIED marker')

    tmp = Path(tempfile.mkdtemp(prefix='exp29_verify_'))
    try:
        for n in ('metrics.csv', 'runs.csv'):
            shutil.copy2(res / n, tmp / n)
        A0 = json.loads((res / 'analysis.json').read_text())
        G0 = json.loads((res / 'gates.json').read_text())
        shards_dict = A.read_shards(tmp)
        cells = A.build_cell_trajectories(cfg, shards_dict)
        tab = A.tstar_table(cells, cfg['analysis']['eps_star'], int(cfg['grid']['H4_horizons'][-1]))
        point, fits, _, _, g = A.full_analysis(
            cfg, tab, cfg['analysis']['bootstrap_draws'], workers, cfg['analysis']['analysis_seed']
        )
        for k, v in A0['point'].items():
            if v is None or (isinstance(v, float) and math.isnan(v)):
                need(point[k] is None or math.isnan(point[k]), f'point estimate {k} nan mismatch: {v} vs {point[k]}')
                continue
            need(abs(point[k] - v) <= 1e-6 * max(1.0, abs(v)) or (math.isinf(v) and math.isinf(point[k])),
                 f'point estimate {k} differs on rerun: {v} vs {point[k]}')
        v1 = {k: v['verdict'] for k, v in g.items() if isinstance(v, dict) and 'verdict' in v}
        need(v1 == G0['verdicts'], f'verdicts differ on rerun: {v1} vs {G0["verdicts"]}')
        ind = A.independent_check(cfg, tab, fits, cfg['analysis']['independent_fit_tol'])
        need(ind['agree'], f'independent second-fitter disagrees: {ind["disagreements"][:2]}')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int)
    ap.add_argument('--smoke', type=int)
    ap.add_argument('--pilot-job', type=int)
    ap.add_argument('--output')
    ap.add_argument('--prep')
    ap.add_argument('--results', default=str(HERE / 'results'))
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    cfg = C.load_config()
    prep = Path(a.prep) if a.prep else HERE / 'prep'
    allow_cpu = os.environ.get('TDC_ALLOW_CPU') == '1'
    try:
        if a.smoke is not None:
            verify_shard(cfg, a.output, a.smoke, prep, allow_cpu, delete=False, kind='smoke')
            return
        if a.pilot_job is not None:
            verify_shard(cfg, a.output, a.pilot_job, prep, allow_cpu, delete=True, kind='pilot')
            return
        if a.shard is not None:
            verify_shard(cfg, a.output, a.shard, prep, allow_cpu, delete=True, kind='shard')
            return
        t0 = verify_merged(cfg, Path(a.results), a.workers)
    except Fail as e:
        print(f'FAIL: {e}', flush=True)
        sys.exit(1)
    (Path(a.results) / 'verify_log.json').write_text(
        json.dumps(dict(result='PASS', seconds=round(time.time() - t0, 1)), indent=1)
    )
    print(f'PASS ({time.time() - t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
