# Experiment 32 results: pooled verdict on the main hypothesis (training history versus intrinsic difficulty)

**Doc link:** <https://github.com/brando90/the-difficulty-confound/blob/main/experiments/32_main_hypothesis_pooled_verdict_start_13Dec2026/results.md>

**As of:** 12-13-2026, PST. **Status:** DONE (CPU only, no new GPU runs, no LLM in the analysis; LLM reviewers in QA only). Harness: plain Python + numpy (`recompute32.py`, `bits_reversal32.py`, `verify32.py`), reading committed tables at `6e260e63`. No frozen gate is changed or re-decided here. This folder (1) pools the frozen verdicts, (2) recomputes the feedforward reversal gates of archive 03, 04, 05 and 06 from committed tables with code that shares nothing with the original analyses, and (3) adds one exploratory check: what is left of the reversal at the largest width?

## Bottom line

- **Main hypothesis, as the paper operationalises it (on a fixed task, changing only the training mixture reverses which items look harder): CONFIRMED on controlled exact addition, as a width-averaged, finite-budget effect.** Four eight-seed feedforward studies pass their frozen reversal gate (>= 10 points each way, 95% seed-block interval above 0), and all four are recomputed here to 1e-9: archive 03 **25.30 [23.14, 27.26] / 24.58 [22.88, 26.19]** points, 04 **24.07 [22.80, 25.46] / 24.48 [22.77, 26.06]**, 05 (pretraining histories) **39.01 [36.31, 41.57] / 39.27 [37.02, 41.54]**, 06 (carry marginals matched, pure contrast) **22.35 [20.60, 24.00] / 17.74 [14.62, 21.12]**. The causal-transformer study 11 also passes its accuracy reversal (**15.67 [12.13, 19.10] / 15.70 [12.89, 18.17]**, quoted from the frozen summary, not recomputed here), while its bits reversal and two other gates are NOT ESTABLISHED. Item difficulty fitted under one mixture does not carry over to another (Exp 31, a Rasch re-analysis of the archive 03 and 06 networks: cross-entropy gap **0.467 [0.432, 0.502]** and **0.300 [0.265, 0.335]** nats, threshold 0.05; its G3b gate failed).
- **New here (exploratory, not a gate): the reversal is a small-capacity effect. The frozen 10-point bar fails at the largest width in 03, 04, 05 and 06.** Accuracy leads at the largest width: 03 (width 256) **2.30 [1.50, 3.22] / 1.46 [1.08, 1.79]**; 04 (width 384) **0.55 [0.28, 0.81] / 0.24 [0.11, 0.39]** (exactly 0 on 1/8 and 2/8 seeds, which are perfect on both strata); 05 (width 384, seed mean; no per-width interval computed) **7.04 / 7.51**; 06 full-stratum contrast (width 384) **7.02 [6.30, 7.77] / 3.13 [2.65, 3.65]**. Log-loss leads stay positive on 8/8 seeds but also shrink: 03 from 4.41 / 4.18 bits/answer at width 32 to **0.121 [0.071, 0.182] / 0.061 [0.049, 0.074]**; 04 from 3.78 / 3.82 to **0.026 [0.014, 0.038] / 0.012 [0.008, 0.017]**; 06 from 3.43 / 2.40 to **0.494 [0.430, 0.545] / 0.162 [0.142, 0.183]**. So both accuracy and loss gaps shrink toward zero with width at a fixed 3,000-step budget; loss only keeps finer resolution near the accuracy ceiling. In the transformer studies the residual is not there: archive 10 saturates below 0.005 bits on both strata at widths 64-384, and archive 11's online-code (prequential bits) reversal after q = 0.9 is -0.0006 [-0.0075, +0.0056] bits/item.
- **Not established on real language models.** The frozen g1 main tier (A1-A3b: 3 seeds at 40M tokens) has not run. At 10M tokens and lr 5e-6 (3-seed check, not a frozen gate), easy-only minus hard-only on GSM8K is **-0.94 [-2.98, +1.09]** points (paired seed differences -2.05, -0.91, +0.15 from item counts), so A1's support conditions (>= +3, lower bound > 0, all seeds > 0) are not met and its falsification bar (upper bound < +1) is not met either; at lr 2e-5 it is **+1.87 [+0.03, +3.69]**. The 40M seed-0 preview (Exp 28) is **-1.29 [-4.25, +1.59]** (A1), **+2.29 [-2.29, +6.87]** on MATH-500 levels 4-5 (A2), **-0.76 [-3.41, +1.82]** (A3a), status UNRESOLVED. Training history still moves the LLM's scores: hard maths minus web text **+20.47 [17.51, 23.50]** GSM8K points, and fresh hard data minus a 15x-repeated hard slice (A3b preview, confounded with lower document diversity) **+10.61 [7.66, 13.50]**. Exp 31's real-LLM gate G7 (within-family item-difficulty agreement exceeds between-family agreement, i.e. family-specific difficulty) failed: 2 of 26 matrices Holm-significant over 65 models with one eligible family pair (Qwen, Yi), line 9, median T 0.022.

**One-line verdict:** confirmed for the controlled-addition claim the paper makes, with a new and necessary caveat that the accuracy effect is concentrated at small widths and fails the 10-point bar at the largest width; not established for real LLMs (no clear easy-versus-hard difference so far, frozen main tier unrun).

## Gate table (frozen verdicts; "recomputed" = matched here to 1e-9, otherwise quoted)

Inclusion rule: every archive study whose gates test the training-history claim on the addition task (01, 03-11), Exp 31 (difficulty invariance) and the g1 LLM plan. Archive 02 (held-out predictive laws, no reversal gate) and the complexity-versus-alignment series 12-30 (a different question: complexity versus target share) are left out.

| Study | Gate | Frozen verdict | Numbers | Here |
|---|---|---|---|---|
| archive 01 | exposure recovers gap without > 5-point control loss | NOT ESTABLISHED (recovery 94.34% [92.74, 95.86] passes; control -6.08 points fails) | | quoted |
| archive 03 | answer-matched ranking reversal | SUPPORTED | 25.30 / 24.58 | recomputed |
| archive 04 | ranking reversal (fresh seeds, unseen splits) | SUPPORTED | 24.07 / 24.48 | recomputed |
| archive 05 | pretraining-history reversal | SUPPORTED | 39.01 / 39.27 | recomputed |
| archive 05 | remediation with strict no-harm retention | SUPPORTED | 87.55% [83.60, 90.72] recovered, control +1.09 [+0.33, +1.89] | quoted |
| archive 06 | pure compositional reversal, carry marginals matched | SUPPORTED | 22.35 / 17.74 (full-stratum 22.39 / 18.07) | recomputed |
| archive 07 | online-code (prequential MDL) reversal; remediation | SUPPORTED; remediation NOT ESTABLISHED (81.09% vs 85% line) | | quoted |
| archive 08 | RL (verifiable reward) utility reversal; additive utility law | SUPPORTED (29.07 / 32.70); law NOT ESTABLISHED | | quoted |
| archive 09 | headroom bound; probe inside bound; group-size signal | SUPPORTED (73.72% [70.43, 77.26]); NOT ESTABLISHED (8.10% [2.52, 14.39] vs 10%); NOT ESTABLISHED (0.96% [0.44, 1.54]) | | quoted |
| archive 10 | transformer replication | all 5 NOT ESTABLISHED (ceiling at widths 64-384) | | quoted |
| archive 11 | transformer accuracy reversal; online-code law; bits reversal; loss law; remediation | SUPPORTED (15.67 / 15.70); SUPPORTED (18.84% [5.88, 34.16]); NOT ESTABLISHED (online-code gap after q = 0.9: -0.0006 [-0.0075, +0.0056] bits/item); NOT ESTABLISHED (0.99% [-11.40, 5.66]); NOT ESTABLISHED (initial-gap lower bound 12.13 < 15) | | quoted |
| Exp 31 | G4a difficulty does not carry across mixtures; G3b within-stratum item variance | G4a SUPPORTED in D1 and D2; D3's primary gate (step 1000) fails at 0.010 [0.006, 0.013], down from 0.806 [0.786, 0.827] at step 0; G3b FAILED (0.604 [0.57, 0.64], 0.409 [0.34, 0.48] vs < 0.25); G7 on 65 LLMs FAILED | 0.467 / 0.300 nats | quoted |
| g1 3-seed check (10M tokens) | E - H on GSM8K (not the frozen 40M gate) | non-gate check; A1-style support not met at 5e-6 | -0.94 [-2.98, +1.09] | quoted |
| g1 main tier (40M), Exp 28 | A1, A2, A3a, A3b | UNRESOLVED preview, 1 of 3 seeds | -1.29, +2.29, -0.76, +10.61 | quoted |

## Independent recompute (this folder)

Two scripts that import no repo analysis code, each reading a different committed table:

| Study (contrast) | Frozen (points) | `recompute32.py` (intervention_seed_width.csv) | `bits_reversal32.py` (test_metrics.csv, final step) |
|---|---|---|---|
| 03 (e_low / e_high) | 25.30 [23.14, 27.26] / 24.58 [22.88, 26.19] | 25.30 [23.14, 27.30] / 24.58 [22.89, 26.22] | 25.30 [23.13, 27.29] / 24.58 [22.90, 26.19] |
| 04 (e_low / e_high) | 24.07 [22.80, 25.46] / 24.48 [22.77, 26.06] | 24.07 [22.79, 25.46] / 24.48 [22.78, 26.06] | 24.07 [22.82, 25.44] / 24.48 [22.75, 26.06] |
| 05 (e_low / e_high) | 39.01 [36.31, 41.57] / 39.27 [37.02, 41.54] | 39.01 [36.27, 41.57] / 39.27 [37.00, 41.53] | not computed (different table layout) |
| 06 (pure, the cited gate) | 22.35 [20.60, 24.00] / 17.74 [14.62, 21.12] | 22.35 [20.60, 23.97] / 17.74 [14.64, 21.11] | not computable (test_metrics rows are whole strata, 1,440 items; the pure cell is 720) |
| 06 (full-stratum e_low / e_high) | 22.39 [20.78, 23.93] / 18.07 [14.78, 21.61] | 22.39 [20.80, 23.91] / 18.07 [14.79, 21.60] | 22.39 [20.81, 23.90] / 18.07 [14.81, 21.63] |

Point estimates match to 1e-9; intervals differ by bootstrap draws only (at most 0.04 points). `verify32.py` asserts each pooled point to 1e-9, each pooled interval end within 0.1 point, the frozen 10-point gate on 03, 04, 05 and on 06's pure contrast, every 03/04/06 largest-width lower bound in bits_reversal32.json above 0, and a negative width slope for 03, 04, 05 and both 06 contrasts: **VERIFY PASS**. It checks the JSON outputs against the frozen summaries; it does not parse results.md. Archive 11 has no per-seed table committed and was not recomputed.

### Reversal by width (accuracy lead, points, seed mean; exploratory)

| Study | widths | e_low by width | e_high by width | slope per width doubling (e_low; e_high) |
|---|---|---|---|---|
| 03 | 32, 64, 96, 128, 256 | 66.2, 34.1, 15.3, 8.6, 2.3 | 67.5, 32.4, 13.2, 8.3, 1.5 | -21.86 [-23.36, -20.42]; -22.39 [-23.33, -21.51] |
| 04 | 32, 64, 96, 128, 384 | 62.9, 36.2, 12.0, 8.6, 0.5 | 61.0, 39.2, 14.5, 7.5, 0.2 | -17.41 [-17.92, -16.86]; -17.39 [-18.44, -16.07] |
| 05 | 32, 64, 96, 128, 384 | 55.9, 63.8, 38.9, 29.4, 7.0 | 55.7, 58.9, 47.5, 26.8, 7.5 | -15.58 [-17.44, -13.59]; -15.13 [-16.28, -14.13] |
| 06 (full-stratum) | 32, 64, 96, 128, 384 | 50.8, 28.0, 17.1, 9.0, 7.0 | 44.2, 30.5, 8.0, 4.5, 3.1 | -12.06 [-13.73, -10.58]; -12.00 [-14.19, -9.90] |
| 06 (pure) | 32, 64, 96, 128, 384 | 51.5, 28.4, 16.6, 8.2, 7.0 | 42.7, 30.8, 7.9, 4.3, 3.0 | -12.30 [-13.83, -10.87]; -11.73 [-13.74, -9.53] |

Accuracy at the largest width, final step (training-majority stratum / minority stratum): 03 100.0 / 97.7 (q 0.1) and 100.0 / 98.5 (q 0.9); 04 100.0 / 99.5 and 100.0 / 99.8; 06 99.9 / 92.9 and 99.8 / 96.7 (06 is not a ceiling case). Slopes are ordinary least squares of the seed-mean lead on log2 width over five unevenly spaced, non-linear points (4,000 seed-block draws): a description, not a model. 05's curve is not monotone (rises from width 32 to 64). With 8 seeds, percentile intervals are narrower than Student t(7) intervals; under t(7) every 03/04/06 largest-width lower bound in bits_reversal32.json is still above 0 (e.g. 04 accuracy e_high 0.24 [0.06, 0.42]).

## What this means for the claim

- The paper's claim ("on exact addition, changing only the training mixture reverses which items look harder") holds as stated for its frozen width-averaged gate, replicates in four feedforward studies plus one transformer study, and all four feedforward recomputes match.
- The abstract and Limitations must say that the accuracy reversal is concentrated in small networks: at the largest width the frozen 10-point bar fails in 03, 04, 05 and 06 (0.2 to 7.5 points left), log-loss gaps shrink by 86% to 99.7%, and the transformer studies show no residual online-code reversal (archive 11) or saturate (archive 10). The abstract's "pure compositional difficulty reversal replicates across all widths (15.7-point leads)" should be reworded so the pooled 15.7 is not read as a per-width effect.
- On a real 0.5B model the easy-versus-hard split of maths data has not shown a GSM8K difference, and the frozen gate is unrun. That is a different contrast from the addition result (difficulty level of the training data, not exposure to the tested item type), and the paper should present it as "not tested at the frozen tier" until seeds 1-2 run.

## What did not run, and why

- **g1 main tier seeds 1 and 2** (10 runs: E, H, M, N, Hrep x 2 seeds, Qwen2.5-0.5B, 40M tokens, lr 5e-6; about 7.2 H100-hours at Exp 28's measured 0.72 h/run, about 1.5 h wall-clock on 8 GPUs). Turns Exp 28's preview into gated A1-A3b verdicts.
- **g2 and g3 seed 0** (11 runs at Qwen2.5-0.5B, about 4.5 A100-80GB hours by the plan; never ran because of the Slurm comma bug fixed in Exp 28).
- Why: on 12-13-2026 17:20-17:45 PST every GPU on skampere1 (8x A100-80GB), skampere2 (8x H200) and skampere3 (8x B200) was in use by other users, so none passed `snap.sh`'s free rule (<= 2 GB used, <= 10% utilisation); nothing of theirs was touched. mercury1/2 have 16 GB cards, too small for the frozen micro-batch (the pilot ran out of memory on a 48 GB L40S). Sherlock is excluded by Brando's current rule (SNAP, else the Mac); the Mac has no CUDA and 1.9 GB free disk. Relaunch: `28_*/CKPT_exp28.md` (Sherlock, one `sbatch` line) or `gpu/README.md` section SNAP (stage under `/lfs/<host>/0/brando9/tdc_gpu`; `/dfs/scratch0` is 100% full; data can be re-prepped and checked against the Sherlock manifest SHA-256 `168634…d997`).

## Caveats

- Pooling is of frozen verdicts across studies with different seeds and splits; no meta-analytic interval across studies is claimed.
- The width trend and the largest-width checks were chosen after the frozen studies; they are exploratory.
- g1 numbers come from two budgets (10M and 40M tokens) and are reported side by side, not pooled. The 10M re-grade's own MATH-500 engine-consistency check missed its 1.5-point cap by 0.1.
- Exp 31's D1 and D2 re-analyse the same networks as archive 03 and 06; they are not independent replications.

**TLDR-end:** [the-difficulty-confound: Exp 32] Main hypothesis CONFIRMED on controlled addition as a width-averaged effect (four 8-seed feedforward reversal gates, e.g. 25.30 [23.14, 27.26] / 24.58 [22.88, 26.19] points; recomputed to 1e-9) but, exploratorily, the 10-point bar fails at the largest width in 03, 04, 05 and 06 (0.2-7.5 points left; log-loss gaps also shrink); NOT ESTABLISHED for real LLMs (frozen g1 tier unrun; E-H on GSM8K -0.94 [-2.98, 1.09] at 10M and -1.29 [-4.25, 1.59] at 40M seed 0); g1 seeds 1-2 and g2/g3 seed 0 not run because no SNAP GPU was free.
