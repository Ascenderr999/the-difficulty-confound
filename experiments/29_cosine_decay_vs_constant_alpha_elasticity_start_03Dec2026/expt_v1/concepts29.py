"""Experiment 29 concepts and leak-free train/validation/test references (PROTOCOL Section 2.1-2.2).

Imports Experiment 13, 24, and 25 modules read-only.
- Gated targets: all 6 frozen targets from Experiment 24/25 (hmm_n008_t1..t3, hmm_n032_t1..t3) and their 4 disjoint
  distractors each.
- Dedicated pilot concept: hmm_n032_p1 (role='pilot', never used in gated runs) and its 4 deterministic disjoint
  distractors built via concepts24.make_pool(..., 'disjoint').
- Leak-free evaluation splits:
  * test: 1,024 documents per target/pilot concept (eval_seed = 20261020, identical to Experiments 24, 25, 26).
  * validation: 256 documents per target/pilot concept (val_seed = 20261203, disjoint from train and test).
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
E13 = ROOT / '13_ginc_hmm_complexity_vs_alignment' / 'expt_v1'
E24 = ROOT / '24_similarity_alignment_complexity' / 'expt_v1'
E25 = ROOT / '25_alpha_elasticity_diagnosis' / 'expt_v1'
for p in (E13, E24, E25, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import concepts24 as C24  # noqa: E402
import concepts25 as C25  # noqa: E402
import hmm as H  # noqa: E402
import run as R13  # noqa: E402

PREP_FILES = [
    'tasks.json', 'acceptance_log.json',
    'oracle.npz', 'mixture.npz',
    'val_oracle.npz', 'val_mixture.npz',
    'posterior16.json',
]


def load_config():
    return json.loads((HERE / 'config.json').read_text())


def exp24_config():
    return C25.exp24_config()


def sha256_file(p):
    return R13.sha256_file(p)


def build_all(cfg, log=print, cfg24=None):
    """Build all 6 gated targets + disjoint pools (identical to Exp 24/25) plus pilot concept hmm_n032_p1 + pool."""
    cfg24 = exp24_config() if cfg24 is None else cfg24
    tasks24, acc24 = C24.build_all(cfg24, log)
    cc = cfg['concepts']
    wanted_targets = set(cc['target_ids'])
    tg = [t for t in tasks24 if t['role'] == 'target' and t['task_id'] in wanted_targets]
    tg.sort(key=lambda t: (t['K'], t['task_id']))
    pools = [t for t in tasks24 if t['role'] == 'distractor' and t['similarity'] == cc['pool_similarity']
             and t['target_id'] in wanted_targets]
    pools.sort(key=lambda t: t['task_id'])

    pilot_candidates = [t for t in tasks24 if t['role'] == 'pilot' and t['task_id'] == cc['pilot_id']]
    if not pilot_candidates:
        pilot_candidates = [t for t in tasks24 if t['role'] == 'pilot']
    pilot_t = dict(pilot_candidates[0])
    cc24 = C24.concept_config(cfg24)
    ht = H.from_json(pilot_t['definition'])
    raw_pool = C24.make_pool(cc24, pilot_t, 'disjoint', acc24['h_ref'], acc24['band_bits'], log)
    pilot_pool = []
    s_idx = cc24['similarity_levels'].index('disjoint')
    for d, p in enumerate(raw_pool):
        h = p['h']
        r = np.random.default_rng([cc24['task_sampling_seed'], cc24['pool_seed_tag'], pilot_t['cid'], s_idx, d, 2])
        hr, se = H.entropy_rate(h, r, cc24['entropy_seqs'], cc24['entropy_seq_len'], cc24['entropy_burn_in'])
        pilot_pool.append(dict(
            task_id=f"{pilot_t['task_id']}_disjoint_d{d + 1}",
            cid=2000 + d,
            family='hmm',
            role='distractor',
            target_id=pilot_t['task_id'],
            similarity='disjoint',
            K=int(h['n']),
            K_bits=H.K_bits(h['n'], h['V'], h['q']),
            definition=H.to_json(h),
            process_rank=p['process_rank'],
            attempts=p['attempts'],
            redraw_fraction=cc24['redraw_fraction']['disjoint'],
            shared_fraction=C24.shared_fraction(ht, h),
            emission_overlap_with_target=C24.emission_overlap(ht, h),
            entropy_rate=hr,
            entropy_rate_se=se,
            quick_entropy_rate=p['quick_entropy_rate'],
        ))

    tasks = tg + [pilot_t] + pools + pilot_pool
    acc = dict(
        h_ref=acc24['h_ref'],
        band_bits=acc24['band_bits'],
        exp24_concepts=len(tasks24),
        kept=dict(targets=len(tg), pilot=1, disjoint=len(pools), pilot_disjoint=len(pilot_pool)),
    )
    return tasks, acc


def targets(tasks):
    return sorted([t for t in tasks if t['role'] == 'target'], key=lambda t: (t['K'], t['task_id']))


def pilots(tasks):
    return sorted([t for t in tasks if t['role'] == 'pilot'], key=lambda t: (t['K'], t['task_id']))


def pool_of(tasks, target_id, similarity='disjoint'):
    return sorted(
        [t for t in tasks if t['role'] == 'distractor' and t['target_id'] == target_id and t['similarity'] == similarity],
        key=lambda t: t['task_id'],
    )


def prior_for(alpha, D):
    return [alpha] + [(1.0 - alpha) / D] * D if alpha < 1.0 else [1.0]


def sample_eval_docs(seed, h, cid, n_docs, doc_len):
    return H.sample_docs(h, seed, cid, range(n_docs), doc_len)


def all_alphas(cfg):
    s = set(float(a) for a in cfg['grid']['alphas'] if a < 1.0)
    if cfg['pilot']['alpha'] < 1.0:
        s.add(float(cfg['pilot']['alpha']))
    return sorted(s)


def build_references(cfg, tasks, out):
    cm = {t['cid']: H.from_json(t['definition']) for t in tasks}
    (out / 'data').mkdir(parents=True, exist_ok=True)
    oracle, mixture, val_oracle, val_mixture, post = {}, {}, {}, {}, {}
    L = cfg['concepts']['doc_len']
    ev = cfg['eval']
    alphas = all_alphas(cfg)

    for t in tasks:
        is_dist = t['role'] == 'distractor'
        nd_test = ev['distractor_eval_docs'] if is_dist else ev['eval_docs_per_target']
        docs_test = sample_eval_docs(ev['eval_seed'], cm[t['cid']], t['cid'], nd_test, L)
        with open(out / 'data' / f"{t['task_id']}_test.npz", 'wb') as f:
            np.savez(f, docs=docs_test.astype(np.int16))
        oc_test = H.forward_logprobs(cm[t['cid']], docs_test)
        oracle[t['task_id']] = oc_test

        if is_dist:
            continue

        docs_val = sample_eval_docs(ev['val_seed'], cm[t['cid']], t['cid'], ev['val_docs_per_target'], L)
        with open(out / 'data' / f"{t['task_id']}_val.npz", 'wb') as f:
            np.savez(f, docs=docs_val.astype(np.int16))
        oc_val = H.forward_logprobs(cm[t['cid']], docs_val)
        val_oracle[t['task_id']] = oc_val

        ps = pool_of(tasks, t['task_id'], 'disjoint')
        codes_test = [oc_test] + [H.forward_logprobs(cm[p['cid']], docs_test) for p in ps]
        codes_val = [oc_val] + [H.forward_logprobs(cm[p['cid']], docs_val) for p in ps]
        for a in alphas:
            pr = prior_for(a, len(ps))
            key = f"{t['task_id']}|disjoint|{a:.2f}"
            mixture[key] = H.mixture_from_codes(codes_test, pr)
            val_mixture[key] = H.mixture_from_codes(codes_val, pr)
            post[key] = float(H.posterior_after(codes_test, pr, 16).mean())

    for fname, d in (('oracle.npz', oracle), ('mixture.npz', mixture),
                     ('val_oracle.npz', val_oracle), ('val_mixture.npz', val_mixture)):
        with open(out / fname, 'wb') as f:
            np.savez(f, **d)
    R13.atomic_write_text(out / 'posterior16.json', json.dumps(post, indent=1, sort_keys=True))


def prep_hashes(prep):
    prep = Path(prep)
    files = PREP_FILES + sorted(f'data/{p.name}' for p in (prep / 'data').glob('*.npz'))
    return {f: sha256_file(prep / f) for f in files}


def prepare(cfg, out, log=print, cfg24=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tasks, acc = build_all(cfg, log, cfg24)
    R13.atomic_write_text(out / 'tasks.json', json.dumps(tasks, indent=1))
    R13.atomic_write_text(out / 'acceptance_log.json', json.dumps(acc, indent=1))
    build_references(cfg, tasks, out)
    return tasks, acc


def build_prep(cfg, prep, log=print, cfg24=None):
    prep = Path(prep)
    tmp = prep.parent / f'{prep.name}.tmp-{os.getpid()}'
    shutil.rmtree(tmp, ignore_errors=True)
    tasks, acc = prepare(cfg, tmp, log, cfg24)
    if prep.exists():
        a, b = prep_hashes(prep), prep_hashes(tmp)
        if a != b:
            raise SystemExit(
                f'rebuilt references differ from {prep}: '
                f'{sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))[:5]}'
            )
        shutil.rmtree(tmp)
    else:
        os.replace(tmp, prep)
    return tasks, acc


def load_refs(prep, tasks):
    prep = Path(prep)
    o = np.load(prep / 'oracle.npz')
    m = np.load(prep / 'mixture.npz')
    vo = np.load(prep / 'val_oracle.npz')
    vm = np.load(prep / 'val_mixture.npz')
    docs = {t['task_id']: np.load(prep / 'data' / f"{t['task_id']}_test.npz")['docs'].astype(np.int64) for t in tasks}
    val_docs = {
        t['task_id']: np.load(prep / 'data' / f"{t['task_id']}_val.npz")['docs'].astype(np.int64)
        for t in tasks if t['role'] != 'distractor'
    }
    return dict(
        oracle={k: o[k] for k in o.files},
        mixture={k: m[k] for k in m.files},
        val_oracle={k: vo[k] for k in vo.files},
        val_mixture={k: vm[k] for k in vm.files},
        docs=docs,
        val_docs=val_docs,
    )
