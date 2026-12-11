# Results: Experiment 29, Cosine Learning-Rate Decay vs Constant Schedule Test of Step-Limited Elasticity

**As of:** 12-03-2026.
**Data & splits:** Held-out `test` split (`n = 1,024` 128-token documents/target, `eval_seed = 20261020`, zero overlap with `train` and `validation`); pilot learning-rate choices use independent `validation` split (`n = 256` documents/target, `val_seed = 20261203`) on dedicated pilot concept `hmm_n032_p1` (`seed = 29919`, excluded from all gated fits). Zero-shot critical-batch backtest (`G5`) fits at `B = 128` (`n = 36` `cosine` cells) and evaluates on held-out `B = 16` (`n = 36` `cosine` cells).
**Metric:** Data bill $T^\star$ on matched horizon ladder $\mathcal{H}_4 = \{2^{20}, 2^{22}, 2^{24}, 2^{26}\}$ (tokens to reach held-out `test` learning error $\varepsilon_{\text{learn}} \le 0.10$ bits/token, range $[2^{20}, 2^{26}]$, lower is better; reference $0$ bits/token = exact forward-algorithm Bayes limit).
**Uncertainty:** 95% percentile intervals from stratified cluster bootstrap over `6` independent `(seed, target)` blocks (`29101..29606` across `hmm_n008_t1..t3` and `hmm_n032_t1..t3`, `20,000` draws, `0` degenerate; `p-val=n/a`).
**Models, harness & hardware:** Causal decoder-only transformers `S` (`3,159,552` non-embedding params, base LR `1e-3`) and `M` (`25,220,096` non-embedding params, base LR `6e-4`), custom PyTorch launcher on `skampere1` GPUs 4, 5, 6, 7 (`NVIDIA A100-SXM4-80GB`; `360` gated shards = `144` schedule cells; compute reported separately: `8.1053` physical GPU-card-hours vs `27.2825` gated and `0.7094` pilot training+eval job-slot hours (`32.0658` total `status.tsv` job-slot hours incl. smoke and replay verification); `360/360` replay-verified; statistical analysis: `no LLM, python on skampere1`).

## Pre-Registered Gates (Equal Prominence)

| Gate | Quantity (subtraction order in words) | Estimate | 95% CI | Per replicate (r=1..3) | Verdict | Predicted |
|---|---|---|---|---|---|---|
| **G1** | e_B(cosine, alpha=1): log-token slope on +ln B across B in {16, 128} | 0.59 | [0.553, 0.653] | 0.658, 0.578, 0.551 | **SUPPORTED** | SUPPORTED |
| **G2** | e_alpha(cosine, B=16) minus e_alpha(cosine, B=128) | 0.108 | [0.0581, 0.162] | 0.187, 0.0655, 0.0834 | **SUPPORTED** | SUPPORTED |
| **G3** | B=128: e_alpha(cosine) minus e_alpha(constant) (equivalence in (-0.15, +0.15)) | 0.106 | [0.0456, 0.161] | 0.0703, 0.117, 0.134 | **NOT_ESTABLISHED** | SUPPORTED |
| **G4** | B=16: e_alpha(cosine) minus e_alpha(constant) (equivalence in (-0.15, +0.15)) | -0.234 | [-0.275, -0.165] | -0.165, -0.275, -0.207 | **NOT_SUPPORTED** | SUPPORTED |
| **G5** | 1 - RMSE(step_law) / RMSE(token_law) on held-out B=16 from B=128 cosine fit | 0.428 | [0.389, 0.498] | 0.482, 0.461, 0.397 | **SUPPORTED** | SUPPORTED |

![Experiment 29 results](cosine_elasticity_results.png)

## Elasticities Across Schedules and Batch Sizes (Held-Out Test, `n = 36` Cells per Fit)

| Schedule | B = 16 [95% CI] | B = 128 [95% CI] | B=16 minus B=128 [95% CI] | e_B(alpha=1) [95% CI] |
|---|---|---|---|---|
| `constant` | 0.751 [0.714, 0.773] | 0.304 [0.274, 0.341] | 0.447 [0.419, 0.457] | 0.641 [0.62, 0.664] |
| `cosine` | 0.517 [0.481, 0.577] | 0.41 [0.381, 0.441] | 0.108 [0.0581, 0.162] | 0.59 [0.553, 0.653] |

- **Schedule-efficiency shift (`cosine` minus `constant` mean $\ln T^\star$ across `72` paired cells):** `-1.16 [-1.2, -1.12]` nats.
- **Out-of-sample critical-batch law under cosine decay (`G5`, held-out `B = 16`):** RMSE falls from `1.07` (`token_law`) to `0.614` (`step_law`), relative reduction `0.428 [0.389, 0.498]` (`constant` comparator: `0.536`).
- **Censoring rates vs pre-registered predictions (`PREDICTIONS.md` Section 2):** Overall right-censored `9/144` (`6.2%`, predicted `~6.5% [3%–13%]`); `constant` `9/72` (`12.5%`, predicted `~8% [4%–15%]`); `cosine` `0/72` (`0.0%`, predicted `~5% [1%–11%]`); left-censored at $2^{20}$: `7/144` (predicted `0%`).
- **Disclosed pilot selections (`seed = 29919`, `hmm_n032_p1`, $T_{\text{pilot}} = 2^{23}$):** `{"S|16|constant": 4.0, "S|16|cosine": 8.0, "S|128|constant": 4.0, "S|128|cosine": 4.0, "M|16|constant": 8.0, "M|16|cosine": 8.0, "M|128|constant": 4.0, "M|128|cosine": 4.0}`.
- **Independent second-fitter check:** `AGREE` (max relative difference `1.81e-07`).

## Caveats, Prediction Misses and Secondary Controls

- **Abbreviations:** HMM = hidden Markov model (synthetic data only, exact Bayes limit known); LR = learning rate; CI = confidence interval; RMSE = root-mean-square error; `S`/`M` = small/medium transformer.
- **Prediction misses (`PREDICTIONS.md`):** `G3` came out `NOT_ESTABLISHED` (`0.106`, predicted `SUPPORTED` at `+0.02`); `G4` came out `NOT_SUPPORTED` (`-0.234`, predicted `SUPPORTED` at `+0.01`); `G2` is `0.108` against a predicted range of `[+0.14, +0.38]`; schedule-efficiency shift `-1.16` nats against a predicted `-0.35` to `-0.10`; `cosine` left-censoring at $2^{20}$ `7` cells vs predicted `0%`.
- **Matched-LR control (`M`, `B = 16`, where the pilot chose the same LR multiplier for both schedules):** `e_alpha` falls from `0.749` (`constant`) to `0.393` (`cosine`), so the `G4` drop is not explained by the `S`, `B = 16` LR pick alone.
- **Fixed-horizon cosine (`cosine_fixed26`) on the matched ladder:** `e_alpha` `0.119` (`B = 128`) and `0.628` (`B = 16`) vs matched-horizon `cosine` `0.41` and `0.517`.
- **Scope:** synthetic HMM tasks only, one family of small transformers, no LLM; nothing here claims real-LLM behaviour (that is the planned Experiment 30).

**TLDR-end:** [the-difficulty-confound: Exp 29 results] Verdicts across 360 verified shards (144 schedule cells): G1 SUPPORTED, G2 SUPPORTED, G3 NOT_ESTABLISHED, G4 NOT_SUPPORTED, G5 SUPPORTED.
