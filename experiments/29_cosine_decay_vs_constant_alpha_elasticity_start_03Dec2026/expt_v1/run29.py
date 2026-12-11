"""Experiment 29 runner: check-only, GPU smoke, disclosed calibration pilot + selection, gated shards, and merge.

Imports Experiment 13-GPU (hmm, model, run, gpu_arm), Experiment 24 (concepts24), and Experiment 25 (run25.batch_loss)
read-only. Implements horizon-matched Chinchilla cosine decay (to 0.10 * lr_peak at T_horizon) vs constant LR across
batch_docs in {16, 128} and evaluates both leak-free validation (256 docs) and held-out test (1,024 docs) code lengths
in deterministic float64.
"""
import argparse
import collections
import concurrent.futures as cf
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import shutil
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import concepts29 as C  # noqa: E402

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import gpu_arm as G  # noqa: E402
import hmm as H  # noqa: E402
import model as M  # noqa: E402
import run as R13  # noqa: E402
import run25 as R25  # noqa: E402

SOURCES = ['expt_v1/config.json', 'expt_v1/concepts29.py', 'expt_v1/run29.py']
E13_SOURCES = ['hmm.py', 'model.py', 'run.py', 'gpu_arm.py']
E24_SOURCES = ['concepts24.py', 'analyze24.py', 'config.json']
E25_SOURCES = ['run25.py']
SLICES = ['early', 'middle', 'late', 'all']


def sources_sha():
    out = {s: C.sha256_file(HERE.parent / s) for s in SOURCES}
    out.update({f'e13/{s}': C.sha256_file(C.E13 / s) for s in E13_SOURCES})
    out.update({f'e24/{s}': C.sha256_file(C.E24 / s) for s in E24_SOURCES})
    out.update({f'e25/{s}': C.sha256_file(C.E25 / s) for s in E25_SOURCES})
    return out


# ---------------------------------------------------------------- exact learning-rate schedules (PROTOCOL Section 2.4)

def warmup_steps_for(cfg, S_total):
    m = cfg['model']
    return min(int(m['warmup_cap_steps']), max(int(m['warmup_min_steps']), int(round(float(m['warmup_fraction']) * S_total))))


def lr_mult_at_step(cfg, schedule, s, S_total):
    """Multiplier in (0, 1] at zero-indexed optimizer step s in 0..S_total-1."""
    S_w = warmup_steps_for(cfg, S_total)
    if s + 1 <= S_w:
        return float(s + 1) / float(S_w)
    if schedule == 'constant':
        return 1.0
    if schedule == 'cosine':
        min_r = float(cfg['model']['cosine_min_lr_ratio'])
        u = min(1.0, float((s + 1) - S_w) / float(max(S_total - S_w, 1)))
        return min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(math.pi * u))
    raise ValueError(f'unknown schedule {schedule!r}')


# ---------------------------------------------------------------- bit-identical chunked stream

_CD = {}


def _chunk_init(defs, seed, target_cid, dist_cids, alpha, n_docs, L, batch_docs):
    torch.set_num_threads(1)
    _CD.update(cm={int(k): H.from_json(v) for k, v in defs.items()}, seed=seed, L=L, Bd=batch_docs)
    _CD['cids'], _CD['js'] = H.schedule(seed, target_cid, dist_cids, alpha, n_docs)


def _data_chunk(bounds):
    s_step, e_step = bounds
    Bd, L = _CD['Bd'], _CD['L']
    s0, s1 = s_step * Bd, e_step * Bd
    cc, jj = _CD['cids'][s0:s1], _CD['js'][s0:s1]
    out = np.empty((len(cc), L), np.int16)
    for cid in np.unique(cc):
        m = cc == cid
        out[m] = H.sample_docs(_CD['cm'][int(cid)], _CD['seed'], int(cid), jj[m], L)
    return out.reshape(e_step - s_step, Bd, L)


class ChunkedStream:
    """Yields exact (Bd, L) int16 batches identical to gpu_arm.Stream with vectorized multi-step chunks."""

    def __init__(self, workers, initargs, n_steps, chunk_steps=256):
        self.chunk_steps = max(1, int(chunk_steps))
        self.bounds = [(s, min(n_steps, s + self.chunk_steps)) for s in range(0, n_steps, self.chunk_steps)]
        self.pool = mp.get_context('spawn').Pool(workers, initializer=_chunk_init, initargs=initargs)
        self.q = collections.deque()
        self.next_idx = 0
        self.depth = max(2, 2 * workers)
        self.cur_buf = None
        self.cur_pos = 0

    def get(self):
        if self.cur_buf is None or self.cur_pos >= len(self.cur_buf):
            while len(self.q) < self.depth and self.next_idx < len(self.bounds):
                self.q.append(self.pool.apply_async(_data_chunk, (self.bounds[self.next_idx],)))
                self.next_idx += 1
            self.cur_buf = self.q.popleft().get()
            self.cur_pos = 0
        b = self.cur_buf[self.cur_pos]
        self.cur_pos += 1
        return b

    def close(self):
        self.pool.terminate()
        self.pool.join()


# ---------------------------------------------------------------- smoke, pilot, and gated registries

def smoke_jobs(cfg, tasks):
    tgs = C.targets(tasks)
    s_seed = int(cfg['smoke']['seed'])
    T_h = int(cfg['smoke']['T_checkpoints'][-1])
    B_hi = max(int(b) for b in cfg['grid']['batch_docs_list'])
    B_lo = min(int(b) for b in cfg['grid']['batch_docs_list'])
    return [
        dict(smoke=0, block_id='SMOKE0', replicate=0, size='S', target_id=tgs[0]['task_id'], level=int(tgs[0]['K']),
             batch_docs=B_hi, arm='none', alpha=1.0, schedule='constant', T_horizon=T_h,
             lr_multiplier=1.0, seed=s_seed),
        dict(smoke=1, block_id='SMOKE1', replicate=0, size='M', target_id=tgs[-1]['task_id'], level=int(tgs[-1]['K']),
             batch_docs=B_lo, arm='hmm', alpha=0.05, schedule='cosine', T_horizon=T_h,
             lr_multiplier=8.0, seed=s_seed),
    ]


def n_pilot_jobs(cfg):
    p = cfg['pilot']
    return len(p['sizes']) * len(p['batch_docs_list']) * len(p['schedules']) * len(p['lr_multipliers'])


def pilot_job(cfg, tasks, j):
    p = cfg['pilot']
    n_tot = n_pilot_jobs(cfg)
    if not 0 <= j < n_tot:
        raise ValueError(f'pilot job {j} outside 0..{n_tot - 1}')
    pt = next(t for t in tasks if t['task_id'] == p['target_id'])
    sizes_m_first = sorted(p['sizes'], key=lambda z: 0 if z == 'M' else 1)
    idx = np.unravel_index(
        j, (len(sizes_m_first), len(p['batch_docs_list']), len(p['schedules']), len(p['lr_multipliers']))
    )
    return dict(
        pilot_job=int(j),
        block_id='PILOT',
        replicate=0,
        size=sizes_m_first[idx[0]],
        target_id=pt['task_id'],
        level=int(pt['K']),
        batch_docs=int(p['batch_docs_list'][idx[1]]),
        arm=p['arm'],
        alpha=float(p['alpha']),
        schedule=p['schedules'][idx[2]],
        T_horizon=int(p['T_checkpoints'][-1]),
        lr_multiplier=float(p['lr_multipliers'][idx[3]]),
        seed=int(p['seed']),
    )


def load_pilot_selection(out):
    sel_path = Path(out) / 'pilot' / 'pilot_selection.json'
    if not sel_path.exists():
        raise SystemExit(f'missing {sel_path}: run and select the disclosed calibration pilot first')
    return json.loads(sel_path.read_text())


def checkpoints_for_job(cfg, job):
    T_h = int(job['T_horizon'])
    T_max = int(cfg['grid']['H4_horizons'][-1])
    if T_h == T_max:
        return [int(T) for T in cfg['grid']['full_T_checkpoints'] if int(T) <= T_h]
    return [T_h]


def gated_jobs(cfg, tasks, lr_selected):
    """Deterministic 360-shard gated registry (72 constant at 2^26 + 288 cosine across H4={2^20,2^22,2^24,2^26}).

    Ordered longest-first (M before S, largest T_horizon first, B=16 before B=128) to minimize multi-GPU tail idle time.
    """
    g = cfg['grid']
    raw = []
    T_max = int(g['H4_horizons'][-1])
    for sz in g['sizes']:
        for blk in g['blocks']:
            for B in g['batch_docs_list']:
                for arm, alpha in g['cells']:
                    # 1) constant trajectory to T_max
                    m_const = float(lr_selected[f'{sz}|{int(B)}|constant'])
                    raw.append(dict(
                        block_id=blk['block_id'],
                        replicate=int(blk['replicate']),
                        size=sz,
                        target_id=blk['target_id'],
                        level=int(blk['K']),
                        batch_docs=int(B),
                        arm=arm,
                        alpha=float(alpha),
                        schedule='constant',
                        T_horizon=T_max,
                        lr_multiplier=m_const,
                        seed=int(blk['seed']),
                    ))
                    # 2) 4 matched-horizon cosine trajectories across H4
                    m_cos = float(lr_selected[f'{sz}|{int(B)}|cosine'])
                    for T_h in g['H4_horizons']:
                        raw.append(dict(
                            block_id=blk['block_id'],
                            replicate=int(blk['replicate']),
                            size=sz,
                            target_id=blk['target_id'],
                            level=int(blk['K']),
                            batch_docs=int(B),
                            arm=arm,
                            alpha=float(alpha),
                            schedule='cosine',
                            T_horizon=int(T_h),
                            lr_multiplier=m_cos,
                            seed=int(blk['seed']),
                        ))
    raw.sort(key=lambda j: (
        0 if j['size'] == 'M' else 1,
        -j['T_horizon'],
        j['batch_docs'],
        j['schedule'],
        j['block_id'],
        -j['alpha'],
    ))
    for i, jb in enumerate(raw):
        jb['shard'] = i
    return raw


def run_name(job):
    hexp = int(round(math.log2(job['T_horizon'])))
    return (f"{job['seed']}_{job['target_id']}_B{job['batch_docs']}_{job['schedule']}H{hexp}_"
            f"{job['arm']}_{job['alpha']:.2f}_x{job['lr_multiplier']:g}_{job['size']}")


def model_config(cfg, size):
    m = cfg['model']
    layers, d, heads = m['sizes'][size]
    return dict(
        n_layers=layers, d_model=d, n_heads=heads, d_mlp=4 * d,
        vocab=m['vocab'], max_positions=m['max_positions'],
        expected_params=m['expected_params'][size],
        expected_nonembedding=m['expected_nonembedding'][size],
    )


def train_config(cfg):
    m = cfg['model']
    return dict(weight_decay=m['weight_decay'], betas=m['betas'])


def job_lr(cfg, job):
    return float(cfg['model']['lr_table'][job['size']]) * float(job['lr_multiplier'])


def stream_inputs(cfg, tasks, job, n_docs):
    target = next(t for t in tasks if t['task_id'] == job['target_id'])
    pool = C.pool_of(tasks, job['target_id'], 'disjoint') if job['alpha'] < 1.0 else []
    L = int(cfg['concepts']['doc_len'])
    Bd = int(job['batch_docs'])
    defs = {str(t['cid']): t['definition'] for t in [target] + pool}
    dist = [p['cid'] for p in pool]
    cids, _ = H.schedule(job['seed'], target['cid'], dist, job['alpha'], n_docs)
    return (defs, job['seed'], target['cid'], dist, job['alpha'], n_docs, L, Bd), cids, target, pool


def mixture_ref(refs, job, oc, val=False):
    if job['alpha'] >= 1.0 or job['arm'] == 'masked':
        return oc
    tbl = refs['val_mixture'] if val else refs['mixture']
    return tbl[f"{job['target_id']}|disjoint|{job['alpha']:.2f}"]


# ---------------------------------------------------------------- training one run

def train_run(cfg, tasks, refs, job, lr_peak, T_checkpoints, d, device, log):
    t0 = time.time()
    L = int(cfg['concepts']['doc_len'])
    V = int(cfg['concepts']['V_model_tokens'])
    Bd = int(job['batch_docs'])
    eval_batch = int(cfg['model']['eval_batch_docs'])
    T_horizon = int(job['T_horizon'])
    if T_checkpoints[-1] != T_horizon:
        raise ValueError(f'last checkpoint {T_checkpoints[-1]} != T_horizon {T_horizon}')
    n_docs = T_horizon // L
    if n_docs % Bd != 0:
        raise ValueError(f'n_docs={n_docs} not divisible by batch_docs={Bd}')
    n_steps = n_docs // Bd
    t_set = set(T_checkpoints)
    for T in T_checkpoints:
        if T % (Bd * L) != 0:
            raise ValueError(f'checkpoint T={T} not divisible by Bd*L={Bd * L}')

    args, cids, target, pool = stream_inputs(cfg, tasks, job, n_docs)
    workers = int(cfg['model']['data_workers'])
    chunk_steps = int(cfg['model'].get('chunk_steps', 256))
    stream = ChunkedStream(workers, args, n_steps, chunk_steps=chunk_steps)
    masked = job['arm'] == 'masked' and job['alpha'] < 1.0
    is_target = torch.from_numpy(cids == target['cid'])

    torch.manual_seed(int(job['seed']))
    model = M.build_model(model_config(cfg, job['size'])).to(device)
    opt = G.make_optimizer(train_config(cfg), model, lr_peak)
    sched_name = job['schedule']
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_mult_at_step(cfg, sched_name, s, n_steps)
    )
    S_w = warmup_steps_for(cfg, n_steps)
    lr_first = lr_peak * lr_mult_at_step(cfg, sched_name, 0, n_steps)
    lr_at_peak = lr_peak * lr_mult_at_step(cfg, sched_name, S_w - 1, n_steps)
    lr_final = lr_peak * lr_mult_at_step(cfg, sched_name, n_steps - 1, n_steps)

    ck_dir = d / 'checkpoints' / run_name(job)
    ck_dir.mkdir(parents=True)

    oc_test = refs['oracle'][job['target_id']]
    mc_test = mixture_ref(refs, job, oc_test, val=False)
    docs_test = refs['docs'][job['target_id']]

    oc_val = refs['val_oracle'][job['target_id']]
    mc_val = mixture_ref(refs, job, oc_val, val=True)
    docs_val = refs['val_docs'][job['target_id']]

    n_ne = M.nonembedding_count(model)
    sha = hashlib.sha256()
    rows, perpos, drows, counts, losses, T_done = [], [], [], {}, [], []
    diverged_at, steps_run = None, 0
    lr_applied_first = lr_applied_last = None
    t_eval = t_wait = 0.0
    amp = device.type == 'cuda'
    model.train()
    t_loop = time.time()
    log_every = max(64, n_steps // 4)

    try:
        for step in range(n_steps):
            ts = time.time()
            batch = stream.get()
            sha.update(batch.tobytes())
            steps_run = step + 1
            t_wait += time.time() - ts

            cur_lr = float(opt.param_groups[0]['lr'])
            if step == 0:
                lr_applied_first = cur_lr
            lr_applied_last = cur_lr

            x, y = M.inputs_targets(batch, V)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = G.lm_forward(model, x, fast=True)
            if masked:
                rows_t = is_target[step * Bd:(step + 1) * Bd].to(device, non_blocking=True)
                loss = R25.batch_loss(logits, y, V, rows_t) if bool(rows_t.any()) else (logits.float().sum() * 0.0)
            else:
                loss = R25.batch_loss(logits, y, V, None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['model']['grad_clip'])
            opt.step()
            sched.step()

            if (step + 1) % log_every == 0 or step == 0:
                lv = float(loss.item())
                losses.append([step + 1, lv, cur_lr])
                log(f'step {step + 1}/{n_steps} lr {cur_lr:.3e} loss {lv / math.log(2):.4f} bits')

            T = (step + 1) * Bd * L
            if T in t_set:
                ts = time.time()
                m_codes = G.code_lengths(model, docs_test, V, device, batch=eval_batch)
                v_codes = G.code_lengths(model, docs_val, V, device, batch=eval_batch)
                if not (np.all(np.isfinite(m_codes)) and np.all(np.isfinite(v_codes))):
                    diverged_at = T
                    log(f'nonfinite code lengths at T=2^{int(round(math.log2(T)))}: stopping')
                    break
                M.save_npz(model, ck_dir / f'T_{T}.npz')
                T_done.append(T)
                m_doc = (step + 1) * Bd
                counts[str(T)] = {str(int(c)): int((cids[:m_doc] == c).sum()) for c in np.unique(cids[:m_doc])}
                for s in SLICES:
                    lo, hi = cfg['eval']['slices'][s]
                    sm = np.zeros(L, bool)
                    sm[lo - 1:hi] = True
                    mb, ob, xb = m_codes[:, sm].mean(), oc_test[:, sm].mean(), mc_test[:, sm].mean()
                    vmb, vob, vxb = v_codes[:, sm].mean(), oc_val[:, sm].mean(), mc_val[:, sm].mean()
                    per_doc = (m_codes[:, sm] - oc_test[:, sm]).mean(1)
                    rows.append(dict(
                        block_id=job['block_id'], replicate=job['replicate'], seed=job['seed'], size=job['size'],
                        target_id=job['target_id'], K=target['K'], batch_docs=Bd, schedule=sched_name,
                        T_horizon=T_horizon, arm=job['arm'], alpha=job['alpha'], lr_multiplier=job['lr_multiplier'],
                        N=n_ne, T=T, step=step + 1, slice=s,
                        excess_bits=float(mb - ob), ident_bits=float(xb - ob), learn_bits=float(mb - xb),
                        model_bits=float(mb), oracle_bits=float(ob), mixture_bits=float(xb),
                        val_excess_bits=float(vmb - vob), val_ident_bits=float(vxb - vob),
                        val_learn_bits=float(vmb - vxb), val_model_bits=float(vmb),
                        n_tokens=int(sm.sum() * len(docs_test)),
                        val_n_tokens=int(sm.sum() * len(docs_val)),
                        excess_se=float(per_doc.std(ddof=1) / math.sqrt(len(per_doc))),
                    ))
                perpos.append(dict(T=T, model=m_codes.mean(0).tolist(), val_model=v_codes.mean(0).tolist()))
                with torch.no_grad():
                    model.eval()
                    for p in pool:
                        xx, yy = M.inputs_targets(refs['docs'][p['task_id']], V)
                        lp = F.log_softmax(G.lm_forward(model, xx.to(device)).float(), -1)
                        nll = float((-lp.gather(-1, yy.to(device)[..., None])).mean()) / math.log(2.0)
                        drows.append(dict(
                            block_id=job['block_id'], seed=job['seed'], size=job['size'], target_id=job['target_id'],
                            batch_docs=Bd, schedule=sched_name, T_horizon=T_horizon, arm=job['arm'],
                            alpha=job['alpha'], lr_multiplier=job['lr_multiplier'], T=T, distractor_id=p['task_id'],
                            model_bits=nll, oracle_bits=float(refs['oracle'][p['task_id']].mean()),
                        ))
                    model.train()
                t_eval += time.time() - ts
                log(f'checkpoint T=2^{int(round(math.log2(T)))}: test_learn {rows[-1]["learn_bits"]:.4f} bits, '
                    f'val_learn {rows[-1]["val_learn_bits"]:.4f} bits')
    finally:
        stream.close()
    if amp:
        torch.cuda.synchronize()
    t_train = time.time() - t_loop - t_eval
    return dict(
        run=run_name(job), job=job, lr=lr_peak,
        lr_schedule=dict(
            schedule=sched_name, S_total=n_steps, S_warmup=S_w,
            lr_first=lr_first, lr_peak=lr_at_peak, lr_final=lr_final,
            lr_applied_first=lr_applied_first, lr_applied_last=lr_applied_last,
        ),
        N=n_ne, N_total=M.param_count(model),
        T_checkpoints=T_checkpoints, T_done=T_done, diverged_at=diverged_at,
        pool=[p['task_id'] for p in pool], rows=rows, per_position=perpos, distractor_rows=drows,
        counts=counts, stream_sha256=sha.hexdigest(), steps_run=steps_run,
        data_order_seed=[int(job['seed']), 7777], n_docs=int(n_docs), losses=losses,
        train_seconds=round(t_train, 3), eval_seconds=round(t_eval, 3), data_wait_seconds=round(t_wait, 3),
        wall_seconds=round(time.time() - t0, 3), finite=diverged_at is None,
    )


def runtime_info():
    import scipy
    return dict(
        host=socket.gethostname(), python=platform.python_version(), torch=torch.__version__,
        numpy=np.__version__, scipy=scipy.__version__, git_revision=G.git_revision(),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', ''),
        sources=sources_sha(),
    )


def load_prep(prep):
    prep = Path(prep)
    missing = [f for f in C.PREP_FILES if not (prep / f).exists()]
    if missing:
        raise SystemExit(f'{prep} lacks {missing}: run run29.py --check-only first')
    tasks = json.loads((prep / 'tasks.json').read_text())
    return tasks, C.load_refs(prep, tasks), C.prep_hashes(prep)


def run_job(cfg, prep, d, job, lr, Ts, kind, allow_cpu):
    d = Path(d)
    if (d / 'DONE').exists():
        print(f'{kind} {d.name} already DONE', flush=True)
        return
    if d.exists() and any(d.iterdir()):
        raise SystemExit(f'{d} exists without DONE (a crash): move it aside, log it in CKPT_exp29.md, then rerun')
    tasks, refs, ph = load_prep(prep)
    device, hw = G.device_or_die(allow_cpu)
    d.mkdir(parents=True, exist_ok=True)
    log = R13.log_to(d / 'train.log')
    log(f'{kind} {d.name}: {json.dumps(job)} lr_peak {lr:g} T {Ts[0]}..{Ts[-1]} on {hw["gpu"] or "cpu"}')
    rec = train_run(cfg, tasks, refs, job, lr, Ts, d, device, log)
    rec.update(kind=kind, hardware=hw, runtime=runtime_info(), prep_sha256=ph,
               started=time.strftime('%m-%d-%Y %H:%M:%S'))
    R13.atomic_write_text(d / 'run.json', json.dumps(rec))
    log(f'finished in {rec["wall_seconds"]:.1f}s; writing DONE')
    G.finish_dir(d, dict(kind=kind, job=job, lr=lr, run=rec['run']))


def run_smoke(cfg, prep, out, idx, allow_cpu):
    tasks = json.loads((Path(prep) / 'tasks.json').read_text())
    jobs = smoke_jobs(cfg, tasks)
    job = jobs[idx]
    run_job(cfg, prep, Path(out) / 'smoke' / 'shards' / f'{idx:05d}', job, job_lr(cfg, job),
            cfg['smoke']['T_checkpoints'], 'smoke', allow_cpu)


def run_pilot_one(cfg, prep, out, j, allow_cpu):
    tasks = json.loads((Path(prep) / 'tasks.json').read_text())
    job = pilot_job(cfg, tasks, j)
    run_job(cfg, prep, Path(out) / 'pilot' / 'shards' / f'{j:05d}', job, job_lr(cfg, job),
            cfg['pilot']['T_checkpoints'], 'pilot', allow_cpu)


def select_pilot_rule(cfg, records):
    """Frozen pilot rule (PROTOCOL Section 2.5): per (size, batch_docs, schedule), lowest finite val_learn_bits at
    T_pilot; ties within tie_bits go to the smaller lr_multiplier."""
    T_p = cfg['pilot']['T_checkpoints'][-1]
    tie = float(cfg['pilot']['tie_bits'])
    lr_selected = {}
    summary = []
    for size in cfg['pilot']['sizes']:
        for B in cfg['pilot']['batch_docs_list']:
            for sched in cfg['pilot']['schedules']:
                cands = []
                for rec in records:
                    jb = rec['job']
                    if jb['size'] != size or int(jb['batch_docs']) != int(B) or jb['schedule'] != sched:
                        continue
                    all_rows = [r for r in rec['rows'] if r['slice'] == 'all' and int(r['T']) == T_p]
                    if rec['finite'] and all_rows and math.isfinite(all_rows[0]['val_learn_bits']):
                        val_l = float(all_rows[0]['val_learn_bits'])
                        test_l = float(all_rows[0]['learn_bits'])
                    else:
                        val_l, test_l = math.inf, math.inf
                    cands.append(dict(
                        pilot_job=jb['pilot_job'], size=size, batch_docs=int(B), schedule=sched,
                        lr_multiplier=float(jb['lr_multiplier']), lr=float(rec['lr']),
                        finite=bool(rec['finite']), diverged_at=rec['diverged_at'],
                        val_learn_bits=val_l, test_learn_bits=test_l,
                        wall_seconds=float(rec['wall_seconds']),
                    ))
                cands.sort(key=lambda r: r['lr_multiplier'])
                finite_cands = [r for r in cands if math.isfinite(r['val_learn_bits'])]
                if not finite_cands:
                    raise SystemExit(f'every pilot run for ({size}, B={B}, {sched}) diverged')
                best_val = min(r['val_learn_bits'] for r in finite_cands)
                winner = min(
                    (r for r in finite_cands if r['val_learn_bits'] <= best_val + tie),
                    key=lambda r: r['lr_multiplier'],
                )
                lr_selected[f'{size}|{int(B)}|{sched}'] = winner['lr_multiplier']
                summary.extend(cands)
    return lr_selected, summary


def pilot_select(cfg, prep, out):
    out = Path(out)
    n_tot = n_pilot_jobs(cfg)
    recs = []
    for j in range(n_tot):
        d = out / 'pilot' / 'shards' / f'{j:05d}'
        if not (d / 'DONE').exists():
            raise SystemExit(f'pilot job {j} is not DONE ({d})')
        recs.append(json.loads((d / 'run.json').read_text()))
    lr_sel, summary = select_pilot_rule(cfg, recs)
    tasks = json.loads((Path(prep) / 'tasks.json').read_text())
    g_jobs = gated_jobs(cfg, tasks, lr_sel)
    pilot_slot_h = sum(r['wall_seconds'] for r in recs) / 3600.0
    by_sb = {}
    for r in summary:
        by_sb.setdefault((r['size'], r['batch_docs']), []).append(r['wall_seconds'])
    T_p = float(cfg['pilot']['T_checkpoints'][-1])
    # Single-GPU pilot runs scale linearly with T_horizon/T_pilot; under 4 jobs/GPU sharing on 4 GPUs, card_h ~ 1.25x
    # single-GPU exclusive hours (calibrated against Exp 26's 9.80 physical card-h for 167.6 2^26-equivalents).
    est_single_gpu_sec = sum(
        (jb['T_horizon'] / T_p) * float(np.median(by_sb[(jb['size'], jb['batch_docs'])])) for jb in g_jobs
    )
    payload = dict(
        date=time.strftime('%m-%d-%Y %H:%M:%S'),
        pilot_seed=cfg['pilot']['seed'],
        pilot_target_id=cfg['pilot']['target_id'],
        T_pilot=int(T_p),
        tie_bits=cfg['pilot']['tie_bits'],
        lr_selected=lr_sel,
        n_pilot_runs=n_tot,
        pilot_job_slot_hours=round(pilot_slot_h, 4),
        n_gated_shards=len(g_jobs),
        projected_single_gpu_hours=round(est_single_gpu_sec / 3600.0, 2),
        results=summary,
    )
    R13.atomic_write_text(out / 'pilot' / 'pilot_selection.json', json.dumps(payload, indent=1))
    R13.atomic_write_text(out / 'pilot' / 'gated_registry.json', json.dumps(g_jobs, indent=1))
    print(f'pilot_selection: lr_selected={json.dumps(lr_sel)} n_gated_shards={len(g_jobs)} '
          f'pilot_job_slot_h={pilot_slot_h:.3f} projected_single_gpu_h={est_single_gpu_sec / 3600.0:.2f}', flush=True)
    return payload


def run_shard(cfg, prep, out, i, allow_cpu):
    sel = load_pilot_selection(out)
    tasks = json.loads((Path(prep) / 'tasks.json').read_text())
    jobs = gated_jobs(cfg, tasks, sel['lr_selected'])
    if not 0 <= i < len(jobs):
        raise ValueError(f'shard {i} outside 0..{len(jobs) - 1}')
    job = jobs[i]
    run_job(cfg, prep, Path(out) / 'shards' / f'{i:05d}', job, job_lr(cfg, job),
            checkpoints_for_job(cfg, job), 'shard', allow_cpu)


# ---------------------------------------------------------------- check-only

def _schedule_check(args):
    seed, cid, dist, alpha, n_docs, Bd = args
    cids, _ = H.schedule(seed, cid, dist, alpha, n_docs)
    num = int(round(alpha * 100))
    exact = bool(np.array_equal(np.cumsum(cids == cid), (np.arange(1, n_docs + 1) * num) // 100))
    dc = [int((cids == x).sum()) for x in dist]
    per_batch = (cids == cid).reshape(-1, Bd).sum(1)
    return exact, max(dc) - min(dc), int(per_batch.min()), Bd, alpha


def check_only(cfg, prep, workers, log):
    t0 = time.time()
    tasks, acc = C.build_prep(cfg, prep, log)
    rec = dict(acceptance=acc, checks={})
    tg = C.targets(tasks)
    assert [t['task_id'] for t in tg] == cfg['concepts']['target_ids'], [t['task_id'] for t in tg]
    ref24 = {t['task_id']: t for t in json.loads((C.ROOT / cfg['source']['exp24_tasks']).read_text())}
    same = 0
    for t in tasks:
        if t['task_id'].startswith(cfg['concepts']['pilot_id']):
            h = H.from_json(t['definition'])
            assert H.process_rank(h)[0] == t['K'] == h['n'], t['task_id']
            if t['role'] == 'distractor':
                assert h['etok'].min() >= 150 and t['emission_overlap_with_target'] == 0, t['task_id']
            continue
        r = ref24[t['task_id']]
        assert r['cid'] == t['cid'] and r['definition'] == t['definition'], t['task_id']
        h = H.from_json(t['definition'])
        assert t['process_rank'] == t['K'] == h['n'], t['task_id']
        same += 1
    rec['checks']['identical_to_exp24'] = same
    log(f'{same} gated targets and disjoint distractors identical to Experiment 24/25')

    for s in ('S', 'M'):
        m = M.build_model(model_config(cfg, s))
        rec['checks'][f'params_{s}'] = [M.param_count(m), M.nonembedding_count(m)]

    # Verify exact Bresenham schedule across all batch sizes and shares
    nd = cfg['grid']['H4_horizons'][-1] // cfg['concepts']['doc_len']
    gated_seeds = [int(b['seed']) for b in cfg['grid']['blocks']]
    exp26_seeds = {26999, 26919, 26101, 26202, 26303}
    assert len(set(gated_seeds)) == len(gated_seeds), 'duplicate gated seeds!'
    assert cfg['pilot']['seed'] not in gated_seeds, 'pilot seed reused in gated seeds!'
    assert cfg['smoke']['seed'] not in gated_seeds, 'smoke seed reused in gated seeds!'
    assert not (set(gated_seeds + [cfg['pilot']['seed'], cfg['smoke']['seed']]) & exp26_seeds), 'seed overlaps Exp 26!'

    sched_jobs = [
        (seed, t['cid'], [p['cid'] for p in C.pool_of(tasks, t['task_id'])], a, nd, Bd)
        for t in tg + C.pilots(tasks)
        for Bd in cfg['grid']['batch_docs_list']
        for a in C.all_alphas(cfg)
        for seed in [gated_seeds[0], cfg['pilot']['seed']]
    ]
    with cf.ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_schedule_check, sched_jobs))
    assert all(r[0] for r in res), 'an alpha schedule is not exact'
    for exact, _, min_tb, Bd, a in res:
        if Bd * a >= 1.0:
            assert min_tb >= 1, f'expected >=1 target doc/batch at B={Bd}, alpha={a}, got {min_tb}'
        else:
            assert min_tb == 0, f'expected 0 min target docs/batch at B={Bd}, alpha={a}, got {min_tb}'
    rec['checks']['alpha_schedules'] = dict(
        n=len(sched_jobs), docs_each=nd,
        max_distractor_spread=max(r[1] for r in res),
        min_target_docs_B16_a005=min(r[2] for r in res if r[3] == 16 and r[4] == 0.05),
        min_target_docs_other=min(r[2] for r in res if r[3] * r[4] >= 1.0),
    )
    log(f'schedules exact ({len(sched_jobs)} checked)')

    # Verify pairwise SHA-256 disjointness across train (first 2^15 docs per concept across all 8 seeds), val, and test
    test_h, val_h = set(), set()
    for t in tasks:
        for x in np.load(Path(prep) / 'data' / f"{t['task_id']}_test.npz")['docs']:
            test_h.add(H.doc_hash(x))
        if t['role'] != 'distractor':
            for x in np.load(Path(prep) / 'data' / f"{t['task_id']}_val.npz")['docs']:
                val_h.add(H.doc_hash(x))
    val_test_overlap = len(val_h & test_h)
    assert val_test_overlap == 0, f'{val_test_overlap} validation documents overlap test documents'

    all_seeds = gated_seeds + [int(cfg['pilot']['seed']), int(cfg['smoke']['seed'])]
    assert len(all_seeds) == 8
    train_jobs = [(t['definition'], s, t['cid'], 2 ** 15, cfg['concepts']['doc_len'])
                  for t in tasks for s in all_seeds]
    train_test_hits = 0
    train_val_hits = 0
    with cf.ProcessPoolExecutor(workers) as ex:
        for hs in ex.map(R13._first_doc_hashes, train_jobs):
            train_test_hits += len(hs & test_h)
            train_val_hits += len(hs & val_h)
    assert train_test_hits == 0 and train_val_hits == 0, (train_test_hits, train_val_hits)
    rec['checks']['split_disjointness'] = dict(
        n_seeds_checked=len(all_seeds),
        docs_per_concept_seed=2 ** 15,
        test_docs=len(test_h), val_docs=len(val_h),
        training_docs_checked=len(train_jobs) * (2 ** 15),
        val_test_overlap=val_test_overlap,
        train_test_overlap=train_test_hits,
        train_val_overlap=train_val_hits,
    )
    log(f'train/validation/test pairwise SHA-256 disjoint ({len(train_jobs) * (2 ** 15)} train docs checked)')

    dummy_sel = {f'{z}|{B}|{sc}': 4.0 for z in ('S', 'M') for B in cfg['grid']['batch_docs_list']
                 for sc in cfg['grid']['schedules']}
    n_sh = len(gated_jobs(cfg, tasks, dummy_sel))
    assert n_sh == 360, n_sh
    rec['checks']['pilot_jobs'] = n_pilot_jobs(cfg)
    rec['checks']['gated_shards'] = n_sh
    rec['prep_sha256'] = C.prep_hashes(prep)
    rec['sources'] = sources_sha()
    rec['seconds'] = round(time.time() - t0, 1)
    R13.atomic_write_text(HERE / 'results_check.json', json.dumps(rec, indent=1))
    log('check-only PASS: ' + json.dumps(rec['checks']))
    return rec


# ---------------------------------------------------------------- merge

METRIC_COLS = [
    'block_id', 'replicate', 'seed', 'size', 'target_id', 'K', 'batch_docs', 'schedule', 'T_horizon',
    'arm', 'alpha', 'lr_multiplier', 'N', 'T', 'step', 'slice',
    'excess_bits', 'ident_bits', 'learn_bits', 'model_bits', 'oracle_bits', 'mixture_bits',
    'val_excess_bits', 'val_ident_bits', 'val_learn_bits', 'val_model_bits',
    'n_tokens', 'val_n_tokens', 'excess_se',
]


def merge(cfg, out, prep, dest):
    out, prep, dest = Path(out), Path(prep), Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f'{dest} exists and is not empty')
    sel = load_pilot_selection(out)
    tasks = json.loads((prep / 'tasks.json').read_text())
    expected_jobs = gated_jobs(cfg, tasks, sel['lr_selected'])
    ph = C.prep_hashes(prep)
    recs, shards, ck = [], [], {}
    for i, ej in enumerate(expected_jobs):
        d = out / 'shards' / f'{i:05d}'
        if not (d / 'DONE').exists():
            raise SystemExit(f'shard {i} is not DONE')
        done = json.loads((d / 'DONE').read_text())
        if done['files']['run.json'] != C.sha256_file(d / 'run.json'):
            raise SystemExit(f'shard {i}: run.json does not match DONE')
        rec = json.loads((d / 'run.json').read_text())
        if rec['prep_sha256'] != ph:
            raise SystemExit(f'shard {i} used different concepts or references')
        if rec['job'] != ej:
            raise SystemExit(f'shard {i} job mismatch: {rec["job"]} vs {ej}')
        recs.append(rec)
        ver = json.loads((d / 'VERIFIED').read_text()) if (d / 'VERIFIED').exists() else None
        shards.append(dict(
            shard=i, run=rec['run'], job=rec['job'], lr=rec['lr'], lr_schedule=rec['lr_schedule'],
            hardware=rec['hardware'], sources=rec['runtime']['sources'], wall_seconds=rec['wall_seconds'],
            finite=rec['finite'], diverged_at=rec['diverged_at'],
            done_sha256=C.sha256_file(d / 'DONE'), verified=ver,
        ))
        ck[rec['run']] = {k: v for k, v in done['files'].items() if k.startswith('checkpoints/')}
    if len({json.dumps(s['sources'], sort_keys=True) for s in shards}) != 1:
        raise SystemExit('shards ran different code')

    dest.mkdir(parents=True, exist_ok=True)
    for name in C.PREP_FILES:
        shutil.copy2(prep / name, dest / name)
    shutil.copytree(prep / 'data', dest / 'data')
    shutil.copy2(out / 'pilot' / 'pilot_selection.json', dest / 'pilot_selection.json')

    with open(dest / 'metrics.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, METRIC_COLS)
        w.writeheader()
        for r in recs:
            for row in r['rows']:
                w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in row.items()})
    with open(dest / 'runs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['shard', 'block_id', 'replicate', 'seed', 'size', 'target_id', 'K', 'batch_docs',
                    'schedule', 'T_horizon', 'arm', 'alpha', 'lr_multiplier',
                    'lr_first', 'lr_peak', 'lr_final', 'diverged_at', 'T_last', 'wall_seconds'])
        for r in recs:
            j = r['job']
            ls = r['lr_schedule']
            w.writerow([j['shard'], j['block_id'], j['replicate'], j['seed'], j['size'], j['target_id'], j['level'],
                        j['batch_docs'], j['schedule'], j['T_horizon'], j['arm'], j['alpha'], j['lr_multiplier'],
                        ls['lr_first'], ls['lr_peak'], ls['lr_final'],
                        r['diverged_at'] or '', r['T_done'][-1] if r['T_done'] else '', r['wall_seconds']])
    with open(dest / 'per_position.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['block_id', 'seed', 'size', 'target_id', 'batch_docs', 'schedule', 'T_horizon',
                    'arm', 'alpha', 'lr_multiplier', 'T'] + [f'p{i + 1}' for i in range(128)])
        for r in recs:
            j = r['job']
            for pp in r['per_position']:
                w.writerow([j['block_id'], j['seed'], j['size'], j['target_id'], j['batch_docs'], j['schedule'],
                            j['T_horizon'], j['arm'], j['alpha'], j['lr_multiplier'], pp['T']]
                           + [repr(x) for x in pp['model']])
    with open(dest / 'distractor_loss.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, ['block_id', 'seed', 'size', 'target_id', 'batch_docs', 'schedule', 'T_horizon',
                               'arm', 'alpha', 'lr_multiplier', 'T', 'distractor_id', 'model_bits', 'oracle_bits'])
        w.writeheader()
        for r in recs:
            w.writerows(r['distractor_rows'])

    R13.atomic_write_text(dest / 'mixes.json', json.dumps(
        {r['run']: dict(job=r['job'], pool=r['pool'], counts=r['counts'], stream_sha256=r['stream_sha256'],
                        n_docs=r['n_docs']) for r in recs}, indent=0, sort_keys=True))
    R13.atomic_write_text(dest / 'shards.json', json.dumps(shards, indent=1))
    R13.atomic_write_text(dest / 'checkpoint_sha256.json', json.dumps(ck, indent=1, sort_keys=True))

    state_dir = HERE.parent / 'state'
    accum_card_s = None
    if (state_dir / 'ACCUM_CARD_SECONDS').exists():
        try:
            accum_card_s = float((state_dir / 'ACCUM_CARD_SECONDS').read_text().strip())
        except ValueError:
            accum_card_s = None

    man = dict(
        sources=shards[0]['sources'], prep_sha256=ph, pilot_selection=sel['lr_selected'],
        grid=dict(
            shards=len(recs),
            diverged=[r['run'] for r in recs if not r['finite']],
            verified=sum(1 for s in shards if s['verified']),
            gated_job_slot_hours=round(sum(r['wall_seconds'] for r in recs) / 3600.0, 4),
            pilot_job_slot_hours=sel['pilot_job_slot_hours'],
            physical_card_hours=(round(accum_card_s / 3600.0, 4) if accum_card_s is not None else None),
            gpus=sorted({r['hardware']['gpu'] or 'cpu' for r in recs}),
        ),
    )
    R13.atomic_write_text(dest / 'manifest.json', json.dumps(man, indent=1))
    print(f'merged {len(recs)} shards ({man["grid"]["verified"]} VERIFIED) into {dest}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--smoke', type=int)
    ap.add_argument('--pilot-job', type=int)
    ap.add_argument('--pilot-select', action='store_true')
    ap.add_argument('--shard', type=int)
    ap.add_argument('--merge')
    ap.add_argument('--output')
    ap.add_argument('--prep')
    ap.add_argument('--dest')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    cfg = C.load_config()
    prep = Path(a.prep) if a.prep else HERE / 'prep'
    allow_cpu = os.environ.get('TDC_ALLOW_CPU') == '1'
    if a.check_only:
        prep.parent.mkdir(parents=True, exist_ok=True)
        check_only(cfg, prep, a.workers, R13.log_to(prep.parent / 'check29.log'))
    elif a.smoke is not None:
        run_smoke(cfg, prep, a.output, a.smoke, allow_cpu)
    elif a.pilot_job is not None:
        run_pilot_one(cfg, prep, a.output, a.pilot_job, allow_cpu)
    elif a.pilot_select:
        pilot_select(cfg, prep, a.output)
    elif a.shard is not None:
        run_shard(cfg, prep, a.output, a.shard, allow_cpu)
    elif a.merge:
        merge(cfg, a.merge, prep, Path(a.dest) if a.dest else HERE / 'results')
    else:
        ap.error('nothing to do')


if __name__ == '__main__':
    main()
