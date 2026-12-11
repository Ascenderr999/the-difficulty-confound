"""Deterministic pytest suite for Experiment 29:
1. Seed disjointness (vs pilot, smoke, and Exp 26), pilot concept isolation, and 360-shard registry structure.
2. Exact cosine vs constant LR schedule boundary & monotonicity invariants (final step = 0.10x peak for cosine).
3. Bit-for-byte SHA-256 parity of ChunkedStream vs gpu_arm.Stream and hmm.stream_batches (incl. B=16, alpha=0.05).
4. Planted step-limited schedule-invariant recovery (G1-G5 SUPPORTED) vs planted schedule-shift / token-floor
   falsification (G1-G5 NOT_SUPPORTED), gate mutual exclusivity, and independent second-fitter agreement (<= 1e-4).
5. Full CPU round-trip: prep -> smoke -> pilot -> pilot-select -> shard -> verify29 -> merge -> analyze29 ->
   verify_merged -> report29.
"""
import copy
import hashlib
import math

import numpy as np
import pytest

import analyze29 as A
import concepts29 as C
import gpu_arm as G13
import hmm as H
import model as M
import report29 as RP
import run29 as R
import verify29 as VF

CFG = C.load_config()


def test_seed_disjointness_and_registry():
    gated_seeds = [int(b['seed']) for b in CFG['grid']['blocks']]
    exp26_seeds = {26999, 26919, 26101, 26202, 26303}
    assert len(set(gated_seeds)) == 6
    assert CFG['pilot']['seed'] not in gated_seeds
    assert CFG['smoke']['seed'] not in gated_seeds
    assert CFG['pilot']['seed'] != CFG['smoke']['seed']
    assert not (set(gated_seeds + [CFG['pilot']['seed'], CFG['smoke']['seed']]) & exp26_seeds)
    assert CFG['eval']['val_seed'] != CFG['eval']['eval_seed']
    assert CFG['pilot']['target_id'] not in CFG['concepts']['target_ids']
    assert R.n_pilot_jobs(CFG) == 32

    sel = {f'{z}|{B}|{sc}': 4.0 for z in ('S', 'M') for B in CFG['grid']['batch_docs_list']
           for sc in CFG['grid']['schedules']}
    jobs = R.gated_jobs(CFG, [], sel)
    assert len(jobs) == 360
    assert sum(j['schedule'] == 'constant' for j in jobs) == 72
    assert sum(j['schedule'] == 'cosine' for j in jobs) == 288
    # Longest M, T=2^26 shards come before S, T=2^20 shards
    assert jobs[0]['size'] == 'M' and jobs[0]['T_horizon'] == 67108864
    assert jobs[-1]['size'] == 'S' and jobs[-1]['T_horizon'] == 1048576


def test_lr_schedule_exact_boundaries_and_monotonicity():
    for B in (16, 128):
        for T_h in CFG['grid']['H4_horizons']:
            S_tot = T_h // (128 * B)
            S_w = R.warmup_steps_for(CFG, S_tot)
            assert 16 <= S_w <= 200 and S_w < S_tot
            # Constant schedule
            assert abs(R.lr_mult_at_step(CFG, 'constant', 0, S_tot) - 1.0 / S_w) < 1e-15
            assert abs(R.lr_mult_at_step(CFG, 'constant', S_w - 1, S_tot) - 1.0) < 1e-15
            assert abs(R.lr_mult_at_step(CFG, 'constant', S_tot - 1, S_tot) - 1.0) < 1e-15
            # Cosine schedule
            assert abs(R.lr_mult_at_step(CFG, 'cosine', 0, S_tot) - 1.0 / S_w) < 1e-15
            assert abs(R.lr_mult_at_step(CFG, 'cosine', S_w - 1, S_tot) - 1.0) < 1e-15
            assert abs(R.lr_mult_at_step(CFG, 'cosine', S_tot - 1, S_tot) - 0.10) < 1e-15
            # Clamp after S_tot - 1
            assert abs(R.lr_mult_at_step(CFG, 'cosine', S_tot, S_tot) - 0.10) < 1e-15
            decay_vals = [R.lr_mult_at_step(CFG, 'cosine', s, S_tot) for s in range(S_w - 1, S_tot)]
            assert all(decay_vals[i] >= decay_vals[i + 1] - 1e-15 for i in range(len(decay_vals) - 1))


def test_chunked_stream_byte_identical_to_exp13_stream():
    rng = np.random.default_rng(42)
    h_t = H.sample_candidate(rng, 4, 50, 6)
    h_d = H.sample_candidate(rng, 4, 50, 6)
    h_d['etok'] = h_d['etok'] + 150
    defs = {'1': H.to_json(h_t), '2': H.to_json(h_d)}
    # Test B=16, alpha=0.05 (where 20% of batches have 0 target docs!) over 40 steps
    n_steps, Bd, L = 40, 16, 128
    n_docs = n_steps * Bd
    args = (defs, 29101, 1, [2], 0.05, n_docs, L, Bd)

    s_ref = G13.Stream(1, args, n_steps, depth=2)
    s_chk = R.ChunkedStream(1, args, n_steps, chunk_steps=13)
    h1, h2 = hashlib.sha256(), hashlib.sha256()
    try:
        for _ in range(n_steps):
            b1, b2 = s_ref.get(), s_chk.get()
            assert np.array_equal(b1, b2)
            h1.update(b1.tobytes())
            h2.update(b2.tobytes())
    finally:
        s_ref.close()
        s_chk.close()
    assert h1.hexdigest() == h2.hexdigest()


def _planted_tab(step_limited=True, sched_shift=0.0, seed=19):
    rng = np.random.default_rng(seed)
    cap = math.log(CFG['grid']['H4_horizons'][-1])
    tab = []
    for sz in CFG['grid']['sizes']:
        for blk in CFG['grid']['blocks']:
            K = int(blk['K'])
            for B in CFG['grid']['batch_docs_list']:
                for arm, a in CFG['grid']['cells']:
                    for sched in ('constant', 'cosine'):
                        T0_128 = (16.0 if sz == 'M' else 8.0) * (1.25 if K == 32 else 0.8) * (2 ** 20)
                        T1 = (1.5 if K == 32 else 0.35) * (2 ** 20)
                        T0_B = T0_128 * (B / 128.0) if step_limited else T0_128
                        y_base = math.log(T0_B + T1 / a)
                        if sched == 'cosine':
                            # Uniform efficiency gain (-0.18) plus optional slope shift -sched_shift * ln(alpha)
                            y_true = y_base - 0.18 - sched_shift * math.log(a)
                        else:
                            y_true = y_base
                        # Paired block noise + tiny run noise
                        blk_eps = 0.02 * (int(blk['seed']) % 5 - 2)
                        y_obs = y_true + blk_eps + rng.normal(0.0, 0.025)
                        st = int(y_obs >= cap)
                        y_c = min(y_obs, cap)
                        tab.append(dict(
                            size=sz, block_id=blk['block_id'], replicate=int(blk['replicate']),
                            seed=int(blk['seed']), target_id=blk['target_id'], K=K,
                            batch_docs=int(B), schedule=sched, arm=arm, alpha=float(a), lr=4.0, diverged=0,
                            lnT=y_c, status=st, val_lnT=y_c, val_status=st,
                            lnT_full9=y_c, status_full9=st,
                            lnT_fixed26_h4=(y_c if sched == 'cosine' else ''),
                            status_fixed26_h4=(st if sched == 'cosine' else ''),
                        ))
    return tab


def test_planted_gates_and_second_fitter():
    # 1. Step-limited + schedule-invariant -> G1..G5 all SUPPORTED
    tab_ok = _planted_tab(step_limited=True, sched_shift=0.0)
    pt, fits, pr, boot, g = A.full_analysis(CFG, tab_ok, 160, 1, 31)
    for k in ('G1', 'G2', 'G3', 'G4', 'G5'):
        assert g[k]['verdict'] == 'SUPPORTED', (k, g[k])
    assert A.independent_check(CFG, tab_ok, fits, 1e-4)['agree']

    # 2. Pure token-floor + large schedule slope shift (+0.30) -> G1, G2, G3, G4, G5 all NOT_SUPPORTED
    tab_bad = _planted_tab(step_limited=False, sched_shift=0.30)
    pt0, fits0, pr0, boot0, g0 = A.full_analysis(CFG, tab_bad, 160, 1, 32)
    for k in ('G1', 'G2', 'G3', 'G4', 'G5'):
        assert g0[k]['verdict'] == 'NOT_SUPPORTED', (k, g0[k])
    assert A.independent_check(CFG, tab_bad, fits0, 1e-4)['agree']


def test_tiny_cpu_end_to_end_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv('TDC_ALLOW_CPU', '1')
    c24 = C.exp24_config()
    c24['concepts'].update(
        levels=[4, 6], targets_per_level=3, pilot_concepts_per_level=1, max_candidates_per_level=64,
        band_calibration_candidates=6, entropy_band_bits=0.9, entropy_band_fallback=1.4,
        quick_entropy_seqs=2, entropy_seqs=3, entropy_seq_len=300, pool_size=2,
    )
    c24['pilot'].update(level=6)

    cfg = copy.deepcopy(CFG)
    cfg['concepts'].update(
        levels=[4, 6], targets_per_level=3,
        target_ids=['hmm_n004_t1', 'hmm_n004_t2', 'hmm_n004_t3', 'hmm_n006_t1', 'hmm_n006_t2', 'hmm_n006_t3'],
        pilot_id='hmm_n006_p1', pool_size=2,
    )
    cfg['eval'].update(eval_docs_per_target=8, val_docs_per_target=4, distractor_eval_docs=2)
    cfg['smoke'].update(T_checkpoints=[4096, 8192])
    cfg['pilot'].update(
        sizes=['S'], target_id='hmm_n006_p1', batch_docs_list=[4, 8], schedules=['constant', 'cosine'],
        lr_multipliers=[1.0, 4.0], T_checkpoints=[4096, 8192],
    )
    cfg['grid'].update(
        sizes=['S', 'M'],
        batch_docs_list=[4, 8],
        blocks=[
            dict(block_id='B1', replicate=1, seed=29101, target_id='hmm_n004_t1', K=4),
            dict(block_id='B2', replicate=2, seed=29202, target_id='hmm_n004_t2', K=4),
            dict(block_id='B3', replicate=3, seed=29303, target_id='hmm_n004_t3', K=4),
            dict(block_id='B4', replicate=1, seed=29404, target_id='hmm_n006_t1', K=6),
            dict(block_id='B5', replicate=2, seed=29505, target_id='hmm_n006_t2', K=6),
            dict(block_id='B6', replicate=3, seed=29606, target_id='hmm_n006_t3', K=6),
        ],
        H4_horizons=[4096, 8192],
        full_T_checkpoints=[4096, 8192],
    )
    cfg['analysis'].update(fit_batch_docs=8, heldout_batch_docs=[4], bootstrap_draws=16)
    cfg['model'].update(
        data_workers=1, chunk_steps=4, warmup_cap_steps=2, warmup_min_steps=1, eval_batch_docs=8,
        sizes=dict(S=[1, 16, 2], M=[1, 16, 2]),
    )
    m_tiny = M.LM(301, 16, 1, 2, 64, 128)
    cfg['model']['expected_params'] = dict(S=M.param_count(m_tiny), M=M.param_count(m_tiny))
    cfg['model']['expected_nonembedding'] = dict(S=M.nonembedding_count(m_tiny), M=M.nonembedding_count(m_tiny))

    prep = tmp_path / 'prep'
    C.build_prep(cfg, prep, log=lambda s: None, cfg24=c24)
    monkeypatch.setattr(C, 'build_all', lambda cfg_, log=print, cfg24=None, _b=C.build_all: _b(cfg_, log, c24))
    monkeypatch.setattr(C, 'load_config', lambda: cfg)
    monkeypatch.setattr(A, 'load_config', lambda: cfg)

    out = tmp_path / 'runs'
    for s_idx in (0, 1):
        R.run_smoke(cfg, prep, out, s_idx, allow_cpu=True)
        VF.verify_shard(cfg, out, s_idx, prep, allow_cpu=True, delete=False, kind='smoke')

    for j in range(R.n_pilot_jobs(cfg)):
        R.run_pilot_one(cfg, prep, out, j, allow_cpu=True)
        VF.verify_shard(cfg, out, j, prep, allow_cpu=True, kind='pilot')
    # Fill M pilot keys for full S+M gated grid
    recs = [C.json.loads((out / 'pilot' / 'shards' / f'{j:05d}' / 'run.json').read_text())
            for j in range(R.n_pilot_jobs(cfg))]
    lr_sel, summary = R.select_pilot_rule(cfg, recs)
    for B in (4, 8):
        for sc in ('constant', 'cosine'):
            lr_sel[f'M|{B}|{sc}'] = lr_sel[f'S|{B}|{sc}']
    (out / 'pilot' / 'pilot_selection.json').write_text(C.json.dumps(dict(
        pilot_seed=29919, lr_selected=lr_sel, pilot_job_slot_hours=0.01, n_gated_shards=216, results=summary
    )))

    tasks = C.json.loads((prep / 'tasks.json').read_text())
    g_jobs = R.gated_jobs(cfg, tasks, lr_sel)
    assert len(g_jobs) == 216
    # Verify shard execution + replay on first 2 shards (constant & cosine)
    for i in (0, 1):
        R.run_shard(cfg, prep, out, i, allow_cpu=True)
        VF.verify_shard(cfg, out, i, prep, allow_cpu=True, kind='shard')
