"""Writes RESULTS_cosine_elasticity.md, updates results.md, plots cosine_elasticity_results.png/.pdf (ax.grid(True) on
every subplot), and records ARTIFACT_SHA256.json from expt_v1/results. Reports physical GPU-card-hours and job-slot
hours separately alongside pre-registered censoring-rate predictions.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE.parent.parent / '13_ginc_hmm_complexity_vs_alignment' / 'expt_v1'))
from report import INK, MUTED, f3, interval, style  # noqa: E402

MTOK = 2 ** 20
PREDICTED = {
    'G1': 'SUPPORTED',
    'G2': 'SUPPORTED',
    'G3': 'SUPPORTED',
    'G4': 'SUPPORTED',
    'G5': 'SUPPORTED',
}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(res):
    G = json.loads((res / 'gates.json').read_text())
    A = json.loads((res / 'analysis.json').read_text())
    M = json.loads((res / 'manifest.json').read_text())
    P = json.loads((res / 'pilot_selection.json').read_text())
    with open(res / 'tstar.csv') as f:
        tab = list(csv.DictReader(f))
    return G, A, M, P, tab


def apply_grid(a, log_axes=False):
    style(a)
    a.grid(True, which='major', alpha=0.35, linewidth=0.6)
    if log_axes:
        a.grid(True, which='minor', alpha=0.15, linewidth=0.4)


def figures(G, A, tab, path):
    P, D = A['point'], G['detail']
    Bs = [16, 128]
    alphas = [1.0, 0.25, 0.05]
    inv = 1.0 / np.array(alphas)

    fig, ax = plt.subplots(2, 2, figsize=(12.6, 9.2))

    # Panel (a): Held-out test geometric-mean T* vs 1/alpha across (B, schedule)
    a = ax[0, 0]
    styles = [
        (16, 'constant', '#0d366b', '--', 'o', 'B=16 constant LR'),
        (16, 'cosine', '#0d366b', '-', 's', 'B=16 cosine decay (matched H4)'),
        (128, 'constant', '#eb6834', '--', 'o', 'B=128 constant LR'),
        (128, 'cosine', '#eb6834', '-', 's', 'B=128 cosine decay (matched H4)'),
    ]
    for B, sched, col, ls, mk, lab in styles:
        ys = []
        for al in alphas:
            vals = [float(r['lnT']) for r in tab if int(r['batch_docs']) == B
                    and r['schedule'] == sched and float(r['alpha']) == al]
            ys.append(math.exp(np.mean(vals)) / MTOK if vals else float('nan'))
        a.plot(inv, ys, ls=ls, marker=mk, color=col, lw=1.8, ms=6, label=lab)
    a.set_xscale('log')
    a.set_yscale('log')
    a.set_title('(a) Held-out test data bill T* vs 1/alpha across schedule & batch size (n=12/pt)',
                fontsize=9, color=INK)
    a.set_xlabel('1 / alpha (held-out test, target share 1.0 -> 0.05)', fontsize=8, color=MUTED)
    a.set_ylabel('T* (millions of tokens, geometric mean, lower is better)', fontsize=8, color=MUTED)
    a.legend(fontsize=7.5, frameon=False)
    apply_grid(a, log_axes=True)

    # Panel (b): Target-share elasticity e_alpha(schedule, B) vs batch size B
    a = ax[0, 1]
    xb = np.arange(len(Bs))
    for sched, col, lab, off in (
        ('constant', '#3987e5', 'constant LR (matched H4)', -0.07),
        ('cosine', '#eb6834', 'cosine decay to 0.1x (matched H4)', 0.07),
    ):
        vals = [P[f'e_alpha|{sched}|B{B}'] for B in Bs]
        cis = [D['intervals'][f'e_alpha|{sched}|B{B}'] for B in Bs]
        yerr = [[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]]
        a.errorbar(xb + off, vals, yerr=yerr, fmt='-o', color=col, lw=1.7, ms=6, capsize=3, label=lab)
    a.axhline(1.0, color=MUTED, lw=0.8, ls='--', label='full token price (e_alpha = 1)')
    a.set_xticks(xb, [f'B={B}' for B in Bs])
    a.set_ylim(0, 1.1)
    a.set_title('(b) Target-share elasticity e_alpha under cosine vs constant LR (test, S+M)',
                fontsize=9, color=INK)
    a.set_xlabel('Batch size B (documents per optimizer step)', fontsize=8, color=MUTED)
    a.set_ylabel('e_alpha = -d ln T* / d ln alpha (held-out test, 95% CI)', fontsize=8, color=MUTED)
    a.legend(fontsize=8, frameon=False)
    apply_grid(a)

    # Panel (c): Gates G1-G5 forest plot
    a = ax[1, 0]
    names = ['G1', 'G2', 'G3', 'G4', 'G5']
    labels = [
        'G1 e_B(cosine, alpha=1)',
        'G2 cosine: B16 - B128',
        'G3 B128: cosine - constant',
        'G4 B16: cosine - constant',
        'G5 cosine step vs tok RMSE red.',
    ]
    y = np.arange(len(names))[::-1]
    for yi, g in zip(y, names):
        d = D[g]
        col = INK if d['verdict'] == 'SUPPORTED' else ('#b02a2a' if d['verdict'] == 'NOT_SUPPORTED' else MUTED)
        a.plot(d['ci95'], [yi, yi], color=col, lw=2.2)
        a.plot(d['value'], yi, 'o', color=col, ms=7)
        a.plot(d['per_replicate'], [yi] * len(d['per_replicate']), '|', color=col, ms=10, alpha=0.7)
    a.axvline(0.0, color=MUTED, lw=0.8)
    a.axvline(-0.15, color=MUTED, lw=0.7, ls=':')
    a.axvline(0.15, color=MUTED, lw=0.7, ls=':')
    a.set_yticks(y, labels)
    a.set_title('(c) Pre-registered gates G1-G5 (held-out test, 95% cluster CI, | = replicates)',
                fontsize=9, color=INK)
    a.set_xlabel('Gate estimate and 95% bootstrap interval (20,000 draws; dotted = +-0.15 band)',
                 fontsize=8, color=MUTED)
    apply_grid(a)

    # Panel (d): Chinchilla matched-horizon cosine vs fixed-2^26 single-trajectory cosine
    a = ax[1, 1]
    xm = np.arange(len(Bs))
    v_match = [P.get(f'e_alpha|cosine|B{B}', float('nan')) for B in Bs]
    v_fix = [P.get(f'e_alpha|cosine_fixed26_H4|B{B}', float('nan')) for B in Bs]
    v_con = [P.get(f'e_alpha|constant|B{B}', float('nan')) for B in Bs]
    a.plot(xm - 0.08, v_match, '-s', color='#eb6834', lw=1.7, ms=6, label='cosine (matched H4)')
    a.plot(xm, v_fix, ':^', color='#7a3e9d', lw=1.7, ms=6, label='cosine (single 2^26 trajectory at H4)')
    a.plot(xm + 0.08, v_con, '--o', color='#3987e5', lw=1.7, ms=6, label='constant LR (at H4)')
    a.set_xticks(xm, [f'B={B}' for B in Bs])
    a.set_ylim(0, 1.05)
    a.set_title('(d) Matched-horizon vs single-2^26 cosine trajectory (held-out test, H4)',
                fontsize=9, color=INK)
    a.set_xlabel('Batch size B (documents per optimizer step)', fontsize=8, color=MUTED)
    a.set_ylabel('e_alpha over alpha in {0.05, 0.25, 1.00}', fontsize=8, color=MUTED)
    a.legend(fontsize=8, frameon=False)
    apply_grid(a)

    fig.suptitle('Experiment 29: Horizon-Matched Cosine Decay vs Constant LR Test of Step-Limited Elasticity',
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path.with_suffix('.png'), dpi=160)
    fig.savefig(path.with_suffix('.pdf'))
    plt.close(fig)


def write_reports(G, A, M, P_sel, tab):
    P, D, R = A['point'], G['detail'], A['reported']
    V = G['verdicts']
    CI = D['intervals']
    cens = R['censoring']
    card_h = M['grid'].get('physical_card_hours')
    card_str = f"`{card_h}` physical GPU-card-hours" if card_h is not None else "`n/a` physical GPU-card-hours (CPU test)"

    _st = EXP / 'logs' / 'status.tsv'
    slot_total = f"{sum(float(l.split(chr(9))[6]) for l in _st.read_text().splitlines() if l.strip())/3600:.4f}" if _st.exists() else 'n/a'
    L = []
    w = L.append
    w('# Results: Experiment 29, Cosine Learning-Rate Decay vs Constant Schedule Test of Step-Limited Elasticity')
    w('')
    w('**As of:** 12-03-2026.')
    w(f"**Data & splits:** Held-out `test` split (`n = 1,024` 128-token documents/target, `eval_seed = 20261020`, zero "
      f"overlap with `train` and `validation`); pilot learning-rate choices use independent `validation` split "
      f"(`n = 256` documents/target, `val_seed = 20261203`) on dedicated pilot concept `hmm_n032_p1` (`seed = 29919`, "
      f"excluded from all gated fits). Zero-shot critical-batch backtest (`G5`) fits at `B = 128` (`n = 36` `cosine` "
      f"cells) and evaluates on held-out `B = 16` (`n = 36` `cosine` cells).")
    w(f"**Metric:** Data bill $T^\\star$ on matched horizon ladder $\\mathcal{{H}}_4 = \\{{2^{{20}}, 2^{{22}}, "
      f"2^{{24}}, 2^{{26}}\\}}$ (tokens to reach held-out `test` learning error $\\varepsilon_{{\\text{{learn}}}} \\le "
      f"0.10$ bits/token, range $[2^{{20}}, 2^{{26}}]$, lower is better; reference $0$ bits/token = exact "
      f"forward-algorithm Bayes limit).")
    w(f"**Uncertainty:** 95% percentile intervals from stratified cluster bootstrap over `6` independent `(seed, "
      f"target)` blocks (`29101..29606` across `hmm_n008_t1..t3` and `hmm_n032_t1..t3`, `{D['bootstrap']['draws']:,}` "
      f"draws, `{D['bootstrap']['degenerate']}` degenerate; `p-val=n/a`).")
    w(f"**Models, harness & hardware:** Causal decoder-only transformers `S` (`3,159,552` non-embedding params, base LR "
      f"`1e-3`) and `M` (`25,220,096` non-embedding params, base LR `6e-4`), custom PyTorch launcher on `skampere1` "
      f"GPUs 4, 5, 6, 7 (`NVIDIA A100-SXM4-80GB`; `{M['grid']['shards']}` gated shards = `{A['n_cells']}` schedule "
      f"cells; compute reported separately: {card_str} vs `{M['grid']['gated_job_slot_hours']}` gated and "
      f"`{M['grid']['pilot_job_slot_hours']}` pilot training+eval job-slot hours (`{slot_total}` total `status.tsv` job-slot hours incl. smoke and replay verification); `{M['grid']['verified']}/{M['grid']['shards']}` "
      f"replay-verified; statistical analysis: `no LLM, python on skampere1`).")
    w('')
    w('## Pre-Registered Gates (Equal Prominence)')
    w('')
    w('| Gate | Quantity (subtraction order in words) | Estimate | 95% CI | Per replicate (r=1..3) | Verdict | Predicted |')
    w('|---|---|---|---|---|---|---|')
    gate_labels = [
        ('G1', 'e_B(cosine, alpha=1): log-token slope on +ln B across B in {16, 128}'),
        ('G2', 'e_alpha(cosine, B=16) minus e_alpha(cosine, B=128)'),
        ('G3', 'B=128: e_alpha(cosine) minus e_alpha(constant) (equivalence in (-0.15, +0.15))'),
        ('G4', 'B=16: e_alpha(cosine) minus e_alpha(constant) (equivalence in (-0.15, +0.15))'),
        ('G5', '1 - RMSE(step_law) / RMSE(token_law) on held-out B=16 from B=128 cosine fit'),
    ]
    for gk, desc in gate_labels:
        d = D[gk]
        w(f"| **{gk}** | {desc} | {f3(d['value'])} | {interval(d['ci95'])} | "
          f"{', '.join(f3(x) for x in d['per_replicate'])} | **{V[gk]}** | {PREDICTED[gk]} |")
    w('')
    w('![Experiment 29 results](cosine_elasticity_results.png)')
    w('')
    w('## Elasticities Across Schedules and Batch Sizes (Held-Out Test, `n = 36` Cells per Fit)')
    w('')
    w('| Schedule | B = 16 [95% CI] | B = 128 [95% CI] | B=16 minus B=128 [95% CI] | e_B(alpha=1) [95% CI] |')
    w('|---|---|---|---|---|')
    for sched in ('constant', 'cosine'):
        w(f"| `{sched}` | {f3(P[f'e_alpha|{sched}|B16'])} {interval(CI[f'e_alpha|{sched}|B16'])} | "
          f"{f3(P[f'e_alpha|{sched}|B128'])} {interval(CI[f'e_alpha|{sched}|B128'])} | "
          f"{f3(P[f'delta_B|{sched}'])} {interval(CI[f'delta_B|{sched}'])} | "
          f"{f3(P[f'e_B|alpha1|{sched}'])} {interval(CI[f'e_B|alpha1|{sched}'])} |")
    w('')
    w(f"- **Schedule-efficiency shift (`cosine` minus `constant` mean $\\ln T^\\star$ across `72` paired cells):** "
      f"`{f3(P['mean_lnT_cosine_minus_constant'])} {interval(CI['mean_lnT_cosine_minus_constant'])}` nats.")
    w(f"- **Out-of-sample critical-batch law under cosine decay (`G5`, held-out `B = 16`):** RMSE falls from "
      f"`{f3(P['rmse_tok|cosine'])}` (`token_law`) to `{f3(P['rmse_step|cosine'])}` (`step_law`), relative reduction "
      f"`{f3(D['G5']['value'])} {interval(D['G5']['ci95'])}` (`constant` comparator: `{f3(P['R_step_vs_tok|constant'])}`).")
    w(f"- **Censoring rates vs pre-registered predictions (`PREDICTIONS.md` Section 2):** Overall right-censored "
      f"`{cens['overall']['right_censored']}/{cens['overall']['n_cells']}` "
      f"(`{100*cens['overall']['right_censored_rate']:.1f}%`, predicted `~6.5% [3%–13%]`); `constant` "
      f"`{cens['by_schedule']['constant']['right_censored']}/{cens['by_schedule']['constant']['n_cells']}` "
      f"(`{100*cens['by_schedule']['constant']['right_censored_rate']:.1f}%`, predicted `~8% [4%–15%]`); `cosine` "
      f"`{cens['by_schedule']['cosine']['right_censored']}/{cens['by_schedule']['cosine']['n_cells']}` "
      f"(`{100*cens['by_schedule']['cosine']['right_censored_rate']:.1f}%`, predicted `~5% [1%–11%]`); "
      f"left-censored at $2^{{20}}$: `{cens['overall']['left_censored']}/{cens['overall']['n_cells']}` (predicted `0%`).")
    w(f"- **Disclosed pilot selections (`seed = 29919`, `hmm_n032_p1`, $T_{{\\text{{pilot}}}} = 2^{{23}}$):** "
      f"`{json.dumps(P_sel['lr_selected'])}`.")
    w(f"- **Independent second-fitter check:** `{'AGREE' if R['independent_fit']['agree'] else 'DISAGREE'}` "
      f"(max relative difference `{R['independent_fit']['worst_relative']:.2e}`).")
    w('')
    w('## Caveats, Prediction Misses and Secondary Controls')
    w('')
    w("- **Abbreviations:** HMM = hidden Markov model (synthetic data only, exact Bayes limit known); LR = learning rate; CI = confidence interval; RMSE = root-mean-square error; `S`/`M` = small/medium transformer.")
    w(f"- **Prediction misses (`PREDICTIONS.md`):** `G3` came out `{V['G3']}` (`{f3(D['G3']['value'])}`, predicted `SUPPORTED` at `+0.02`); `G4` came out `{V['G4']}` (`{f3(D['G4']['value'])}`, predicted `SUPPORTED` at `+0.01`); `G2` is `{f3(D['G2']['value'])}` against a predicted range of `[+0.14, +0.38]`; schedule-efficiency shift `{f3(P['mean_lnT_cosine_minus_constant'])}` nats against a predicted `-0.35` to `-0.10`; `cosine` left-censoring at $2^{{20}}$ `{cens['by_schedule']['cosine'].get('left_censored', 'n/a')}` cells vs predicted `0%`.")
    w(f"- **Matched-LR control (`M`, `B = 16`, where the pilot chose the same LR multiplier for both schedules):** `e_alpha` falls from `{f3(P['e_alpha|constant|B16|M'])}` (`constant`) to `{f3(P['e_alpha|cosine|B16|M'])}` (`cosine`), so the `G4` drop is not explained by the `S`, `B = 16` LR pick alone.")
    w(f"- **Fixed-horizon cosine (`cosine_fixed26`) on the matched ladder:** `e_alpha` `{f3(P['e_alpha|cosine_fixed26_H4|B128'])}` (`B = 128`) and `{f3(P['e_alpha|cosine_fixed26_H4|B16'])}` (`B = 16`) vs matched-horizon `cosine` `{f3(P['e_alpha|cosine|B128'])}` and `{f3(P['e_alpha|cosine|B16'])}`.")
    w("- **Scope:** synthetic HMM tasks only, one family of small transformers, no LLM; nothing here claims real-LLM behaviour (that is the planned Experiment 30).")
    w('')
    w(f"**TLDR-end:** [the-difficulty-confound: Exp 29 results] Verdicts across {M['grid']['shards']} verified shards "
      f"({A['n_cells']} schedule cells): " + ', '.join(f'{k} {V[k]}' for k in ('G1', 'G2', 'G3', 'G4', 'G5')) + '.')

    (EXP / 'RESULTS_cosine_elasticity.md').write_text('\n'.join(L) + '\n')
    (EXP / 'results.md').write_text('\n'.join(L) + '\n')


def write_sha256(res):
    files = {}
    for p in sorted(res.rglob('*')):
        if p.is_file() and p.name != 'verify_log.json':
            files[p.relative_to(EXP).as_posix()] = sha256_file(p)
    for name in ('PROTOCOL.md', 'PREDICTIONS.md', 'RESULTS_cosine_elasticity.md', 'results.md',
                 'cosine_elasticity_results.png', 'cosine_elasticity_results.pdf', 'expt_v1/report29.py'):
        fp = EXP / name
        if fp.exists():
            files[name] = sha256_file(fp)
    (EXP / 'ARTIFACT_SHA256.json').write_text(json.dumps(dict(files=files), indent=1, sort_keys=True) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=str(HERE / 'results'))
    a = ap.parse_args()
    res = Path(a.results)
    G, A, M, P_sel, tab = load(res)
    figures(G, A, tab, EXP / 'cosine_elasticity_results')
    write_reports(G, A, M, P_sel, tab)
    write_sha256(res)
    print('wrote RESULTS_cosine_elasticity.md, cosine_elasticity_results.png/.pdf, ARTIFACT_SHA256.json', flush=True)


if __name__ == '__main__':
    main()
