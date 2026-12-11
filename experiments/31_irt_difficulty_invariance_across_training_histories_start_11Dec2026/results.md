# Experiment 31 results (11 Dec 2026): does item difficulty survive a change in training history?

## Bottom line

- **Within the two main arithmetic datasets, item difficulty does not carry over between training mixtures.** D1 (archive 03) and D2 (archive 06), lowest (0.10) versus highest (0.90) mixture at step 3000: a difficulty fitted on the other mixture predicts held-out answers worse than a difficulty fitted on the same mixture by **0.467 nats of cross-entropy (95% interval 0.432 to 0.502) in D1 and 0.300 (0.265 to 0.335) in D2** (other-mixture minus same-mixture, so positive means worse; threshold 0.05). Brier (equals RPS) gap 0.125 and 0.082, TVD gap 0.154 and 0.103 (TVD is the mean over five-model seed blocks; over each full 20-model test split it is 0.176 and 0.129, see the QA section). The cross-mixture Spearman correlation of item accuracy is **-0.72 in D1 and -0.34 in D2**, against within-mixture ceilings of 0.92 and 0.83. G2a, G2b, G3a, G4a, G4b and G5 behave as predicted; G3b missed (below).
- **Most of the gap is a shift per item type**: a stratum-specific ability (one ability per predefined item regime: zero-carry versus two-carry items in D1; single-carry versus the combined zero- and two-carry regime in D2 and D3, so this is a training-regime shift, not a monotone complexity scale) removes 95% (D1, interval 0.946 to 0.961) and 88% (D2, 0.846 to 0.913) of it (G4b, threshold 75%). But item-level departures inside a stratum are not negligible: G2b passes (within-stratum cross-mixture Spearman 0.28 and 0.28 in D1, 0.47 and 0.29 in D2, against within-mixture ceilings of 0.60 to 0.65) and **G3b misses its prediction** (group-by-item variance within strata is 0.60 [0.57, 0.64] of the item variance in D1 and 0.41 [0.34, 0.48] in D2; prediction was under 0.25). In the simulation a pure per-type shift leaves G2b at 0% (n 20 to 160), so the G2b pass is not explained by a per-type shift alone.
- **D3 (archive 07, pretraining histories; secondary, descriptive) falls below the 0.05-nat decision threshold during adaptation (invariance is not established)**: CE gap 0.806 at step 0, 0.208 at 100, 0.073 at 300, **0.010 (0.006 to 0.013) at step 1000**, below the 0.05 threshold; G2a, G2b, G3a, G4a fail to reject invariance, G3b passes; Mantel-Haenszel flags 2.5% and LR-DIF 12.6% of items, MH matches the simulated no-effect cells (2.2%); LR-DIF 12.6% is above the 5.3% to 8.1% of the complete no-DIF comparisons, so these descriptive checks do not establish equality.
- **Real LLMs (E3, 65 models, 26 benchmark matrices): G7 fails.** 2 of 26 matrices are significant after Holm correction (3 of 26 with one model per lineage), 9 of 26 at unadjusted 0.05; the pass line is 9 significant after Holm. Median T (within-family minus between-family Spearman agreement) is 0.022. Only two families (Qwen, Yi) are eligible, so the power is limited and this does not show that real LLM families agree on item difficulty.
- **Simulation (E2, partial: 25,025 of 86,000 replicates; 54 of 226 cells complete)** calibrates the gates: with no exposure effect (8,000 replicates in 8 cells, plus QA cells) G2a, G2b, G3a, G4a and G4b reject in at most 0.5% of replicates in every cell; real ability differences between groups (impact cells, no exposure effect) do not trigger them either. A gap of 0.07 to 0.08 nats (gamma 0.5) is detected in at least 97.5% of runs at every size (20 to 160 models per group). Mantel-Haenszel is conservative (Holm any-flag 0% to 2.5%), LR-DIF is anticonservative (5.2% to 19%; some settings are near nominal); the Andersen-type test has size 7% (SE 1.8%) and power 100% at gamma 1, n 40.

## What each prediction did (plan section 3)

| H | Gate | D1 (step 3000) | D2 (step 3000) | D3 (step 1000, secondary) | Verdict |
|---|---|---|---|---|---|
| H1 | Rasch difficulty order is the reverse of score order | yes, all 5 mixtures at all 3 steps | yes | yes, all steps | Confirmed (also pytest 6/6 and a Lean 4 proof) |
| H2 | G2a: r_x <= 0.5 c, upper limit below | pass (r_x -0.720, c 0.919) | pass (-0.343, 0.831) | fail (0.593, 0.665) | Confirmed in D1, D2 |
| H2 | G2b: within strata, r_x lower limit > 0 and r_x/c upper limit < 0.9 | pass (both strata) | pass (both strata; limits 0.87 and 0.82) | fail | Confirmed in D1, D2 |
| H3 | G3a: SS(group x stratum) >= 2 SS(stratum) | pass (ratio 794) | pass (73) | fail | Confirmed in D1, D2 |
| H3 | G3b: group x item within stratum / item within stratum < 0.25 | **fail** 0.604 | **fail** 0.409 | pass 0.133 | **Missed in D1, D2** |
| H4 | G4a: CE gap >= 0.05, interval above 0 | pass 0.467 | pass 0.300 | fail 0.010 | Confirmed in D1, D2 |
| H4 | G4b: stratum-specific ability removes >= 75% | pass 0.954 | pass 0.880 | not testable (G4a fails) | Confirmed: a shift per item type dominates |
| H5 | G5: balanced group, extra ability per type buys < 0.01 nats | pass (-0.0003, upper -0.0002) | pass (0.0005, upper 0.0010) | pass (0.0002) | Confirmed |
| H6 | G6a Lean 4 identity; G6b simulation | G6a: stored Lean axioms receipt, no sorry; the seeded pytest the protocol asks for is not included and the compiler environment is not pinned; G6b: not evaluated (grid partial) | | | G6a: receipt stored, not recompiled in QA |
| H7 | G7 at least 9 of 26 Holm-significant | | | 2 of 26 | Not passed (prior was 30% pass) |
| H8 | real small LMs, GPU | not run (needs a GPU stage that was not approved) | | | not run |

D1 and D2 are the primary and replication datasets; D3 is secondary and descriptive per the protocol. The pass or fail pattern follows the direction rules stated in the protocol (G2a, G2b, G3a, G4a, G4b pass = non-invariance found; G3b, G5 pass = invariant picture).

## Method in one paragraph

Each dataset has 5 groups (training mixtures or pretraining histories) of 40 models (8 seeds x 5 widths; a seed block is the 5 widths of one seed) answering the same 1,872 (D1) or 2,880 (D2, D3) addition items. Difficulty is a Rasch (one-parameter IRT) fit by marginal maximum likelihood; cross-fits use 4 seed blocks to fit and the other 4 to test, 70 ordered splits, 5 random item halves each. Intervals are leave-one-seed-block-out jackknife intervals with t (7 degrees of freedom), so "n" is 8 seed blocks per group (40 models). Every difference is stated as "A minus B": CE gap = cross-entropy with the other group's difficulty minus with the same group's difficulty; Spearman agreement = mean over splits of the Spearman correlation between group 1 on 4 blocks and group 2 on the other 4. The protocol (PROTOCOL.md) was committed before any item-level analysis; the dated amendments at its end list what changed after (data-check facts, seed IDs, E2 scale and order, G7 in E2, the E3 reading, gate directions).


## E1 pair gates (lowest vs highest mixture, group 0 vs 4), every archived checkpoint

Gap = other-mixture minus same-mixture cross-fit CE (nats; positive = a difficulty fitted on the other mixture predicts worse). 95% jackknife intervals over 8 seed blocks.

| set | step | CE gap [CI] | Brier gap | TVD gap (5-model-block mean) | G4a | ratio (G4b) [CI] | G4b | cross-group Spearman (Pearson) | within-group ceiling | G2a | G2b | MH>5% | LR>5% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 300 | 0.264 [0.254, 0.275] | 0.085 | 0.114 | True | 0.662 [0.651, 0.673] | False | 0.484 (0.478) | 0.931 | False | True | 0.539 | 0.625 |
| D1 | 1000 | 0.627 [0.593, 0.661] | 0.191 | 0.231 | True | 0.911 [0.901, 0.922] | True | -0.261 (-0.228) | 0.921 | True | True | 0.825 | 0.874 |
| D1 | 3000 (primary) | 0.467 [0.432, 0.502] | 0.125 | 0.154 | True | 0.954 [0.946, 0.961] | True | -0.720 (-0.611) | 0.919 | True | True | 0.760 | 0.850 |
| D2 | 300 | 0.332 [0.320, 0.344] | 0.094 | 0.123 | True | 0.648 [0.626, 0.671] | False | -0.003 (0.029) | 0.890 | True | True | 0.613 | 0.670 |
| D2 | 1000 | 0.584 [0.536, 0.632] | 0.166 | 0.205 | True | 0.825 [0.795, 0.854] | True | -0.354 (-0.314) | 0.910 | True | True | 0.808 | 0.860 |
| D2 | 3000 (primary) | 0.300 [0.265, 0.335] | 0.082 | 0.103 | True | 0.880 [0.846, 0.913] | True | -0.343 (-0.258) | 0.831 | True | True | 0.653 | 0.733 |
| D3 | 0 | 0.806 [0.786, 0.827] | 0.236 | 0.291 | True | 0.923 [0.910, 0.937] | True | -0.532 (-0.524) | 0.914 | True | True | 0.935 | 0.974 |
| D3 | 100 | 0.208 [0.194, 0.222] | 0.065 | 0.089 | True | 0.844 [0.810, 0.878] | True | 0.057 (0.117) | 0.831 | True | False | 0.568 | 0.701 |
| D3 | 300 | 0.073 [0.065, 0.082] | 0.023 | 0.031 | True | 0.767 [0.717, 0.817] | True | 0.415 (0.463) | 0.775 | False | False | 0.269 | 0.383 |
| D3 | 1000 (primary) | 0.010 [0.006, 0.013] | 0.003 | 0.004 | False | 0.355 [0.202, 0.508] | not testable (G4a fails) | 0.593 (0.647) | 0.665 | False | False | 0.025 | 0.126 |

## E1 group gates (all five mixtures), every archived checkpoint

| set | step | G3a diff of SS(group x stratum) minus 2 x SS(stratum) [CI] | G3a | G3b ratio [CI] | G3b | G5 CE(1PL) minus CE(stratum-1PL) [CI] | H1 order ok (all mixtures) |
|---|---|---|---|---|---|---|---|
| D1 | 300 | 43.212 [38.340, 48.085] | True | 0.084 [0.077, 0.090] | True | 0.001 [-0.000, 0.001] | True |
| D1 | 1000 | 123.815 [107.877, 139.754] | True | 0.201 [0.188, 0.214] | True | 0.000 [-0.001, 0.001] | True |
| D1 | 3000 | 64.456 [54.657, 74.255] | True | 0.604 [0.569, 0.639] | False | -0.000 [-0.000, -0.000] | True |
| D2 | 300 | 91.327 [80.795, 101.860] | True | 0.288 [0.266, 0.310] | False | 0.000 [-0.000, 0.001] | True |
| D2 | 1000 | 204.456 [160.306, 248.607] | True | 0.334 [0.288, 0.380] | False | 0.000 [-0.000, 0.001] | True |
| D2 | 3000 | 68.434 [47.953, 88.915] | True | 0.409 [0.342, 0.477] | False | 0.001 [0.000, 0.001] | True |
| D3 | 0 | 334.577 [306.617, 362.536] | True | 0.375 [0.333, 0.416] | False | 0.000 [-0.000, 0.001] | True |
| D3 | 100 | 58.353 [47.245, 69.461] | True | 0.207 [0.175, 0.240] | True | 0.001 [-0.000, 0.002] | True |
| D3 | 300 | 12.689 [7.466, 17.913] | True | 0.144 [0.120, 0.169] | True | 0.001 [-0.000, 0.001] | True |
| D3 | 1000 | -1.394 [-2.028, -0.761] | False | 0.133 [0.110, 0.155] | True | 0.000 [-0.000, 0.001] | True |

## E1 primary-pair Andersen-type likelihood-ratio test

- D1 step 3000: LR 36470.8, permutation p 0.0078
- D2 step 3000: LR 39148.9, permutation p 0.0078
- D3 step 1000: LR 3670.7, permutation p 0.0078

Notes. The Andersen-type test is the marginal-likelihood version, not Andersen's conditional-likelihood test (declared deviation; conditional maximum likelihood was not implemented). Its p-value 0.0078 (1/128) is the smallest value the 256 within-seed label flips can give, so it states the direction only. At step 300 G4b fails in D1 and D2 (ratio 0.66 and 0.65): early in training the gap is partly item-level. Step-0 stratum metrics are absent in the repository for D3; the data check used cell counts.

# E3 (real LLMs, WILD): per-matrix results

T is within-family minus between-family Spearman agreement of item accuracy (positive: models of one family agree with each other more than with the other family); null from 20,000 label permutations inside ability terciles; T averages exact 3-versus-3 statistics over 200 random six-model Qwen subsets; the implemented null fixes one six-Qwen plus six-Yi subset for all 20,000 permutations (deviates from Amendment 1, see the QA section). Items per matrix are after the protocol's cap of 2,000. Power limit: only two families have at least 6 models, so there is one family pair; this is not repaired by adding families after seeing results. The release-date split and the Rasch-tree check were not run (no release-date table; no R on this machine).

## E3 WILD, all 65 models

Testable matrices 26; significant after Holm over 26: 2; unadjusted p <= 0.05: 9; G7 threshold 9; G7 pass: False; median T 0.0215.

| matrix | items | T (within minus between Spearman) | 95th pct of null | p | Holm-significant |
|---|---|---|---|---|---|
| arc_challenge | 1170 | 0.0199 | 0.0182 | 0.0285 | False |
| arc_easy | 2000 | 0.0122 | 0.0485 | 0.3023 | False |
| bbeh | 2000 | 0.0214 | 0.0130 | 0.0216 | False |
| bbh | 2000 | 0.0434 | 0.0453 | 0.0938 | False |
| bigcodebench | 1139 | 0.0120 | 0.0438 | 0.2532 | False |
| boolq | 2000 | 0.0273 | 0.0753 | 0.2074 | False |
| chembench | 1756 | 0.0241 | 0.0355 | 0.1242 | False |
| commonsense_qa | 1221 | 0.0269 | 0.0084 | 0.0000 | True |
| drop | 2000 | 0.0330 | 0.0306 | 0.0217 | False |
| finance_fundamentals | 600 | 0.0101 | 0.0412 | 0.2783 | False |
| gsm8k | 1319 | 0.0257 | 0.0288 | 0.0649 | False |
| gsm_symbolic | 2000 | 0.0072 | 0.0746 | 1.0000 | False |
| hellaswag | 2000 | 0.0388 | 0.0480 | 0.0610 | False |
| ifeval | 541 | 0.0384 | 0.0395 | 0.0521 | False |
| math | 2000 | 0.0385 | 0.0413 | 0.0604 | False |
| medqa | 1273 | 0.0217 | 0.0194 | 0.0385 | False |
| mmlu | 2000 | 0.0119 | 0.0060 | 0.0224 | False |
| mmlu_pro | 2000 | 0.0249 | 0.0107 | 0.0196 | False |
| musr | 250 | 0.0085 | 0.0786 | 0.3644 | False |
| paws | 2000 | 0.0050 | 0.0835 | 0.3302 | False |
| piqa | 1803 | -0.0007 | 0.0208 | 0.2788 | False |
| pre_flight | 300 | 0.0029 | 0.0310 | 0.3809 | False |
| race_h | 2000 | 0.0183 | 0.0073 | 0.0000 | True |
| squad | 2000 | 0.1665 | 0.2078 | 0.0636 | False |
| truthfulqa | 817 | 0.0091 | 0.0269 | 0.2707 | False |
| winogrande | 1267 | 0.0239 | 0.0230 | 0.0458 | False |

## E3 WILD, one model per lineage

Testable matrices 26; significant after Holm over 26: 3; unadjusted p <= 0.05: 9; G7 threshold 9; G7 pass: False; median T 0.0192.

| matrix | items | T (within minus between Spearman) | 95th pct of null | p | Holm-significant |
|---|---|---|---|---|---|
| arc_challenge (merged) | 1170 | 0.0223 | 0.0365 | 0.2391 | False |
| arc_easy (merged) | 2000 | 0.0118 | 0.0110 | 0.0393 | False |
| bbeh (merged) | 2000 | 0.0242 | 0.0452 | 0.2369 | False |
| bbh (merged) | 2000 | 0.0453 | 0.0277 | 0.0091 | False |
| bigcodebench (merged) | 1139 | 0.0112 | 0.0144 | 0.1282 | False |
| boolq (merged) | 2000 | 0.0100 | 0.1059 | 0.3662 | False |
| chembench (merged) | 1756 | 0.0221 | 0.0322 | 0.1343 | False |
| commonsense_qa (merged) | 1221 | 0.0234 | 0.0103 | 0.0000 | True |
| drop (merged) | 2000 | 0.0256 | 0.0146 | 0.0111 | False |
| finance_fundamentals (merged) | 600 | 0.0055 | 0.0018 | 0.0000 | True |
| gsm8k (merged) | 1319 | 0.0173 | 0.0178 | 0.0565 | False |
| gsm_symbolic (merged) | 2000 | 0.0007 | 0.0196 | 0.3450 | False |
| hellaswag (merged) | 2000 | 0.0411 | 0.0555 | 0.1854 | False |
| ifeval (merged) | 541 | 0.0381 | 0.1133 | 0.6855 | False |
| math (merged) | 2000 | 0.0269 | 0.0056 | 0.0000 | True |
| medqa (merged) | 1273 | 0.0160 | 0.0108 | 0.0190 | False |
| mmlu (merged) | 2000 | 0.0138 | 0.0135 | 0.0413 | False |
| mmlu_pro (merged) | 2000 | 0.0213 | 0.0354 | 0.0914 | False |
| musr (merged) | 250 | 0.0095 | 0.0892 | 0.4661 | False |
| paws (merged) | 2000 | -0.0095 | 0.0989 | 0.3654 | False |
| piqa (merged) | 1803 | 0.0002 | 0.0427 | 0.4338 | False |
| pre_flight (merged) | 300 | 0.0067 | 0.0312 | 0.2084 | False |
| race_h (merged) | 2000 | 0.0210 | 0.0496 | 0.2191 | False |
| squad (merged) | 2000 | 0.1899 | 0.2054 | 0.0619 | False |
| truthfulqa (merged) | 817 | 0.0083 | 0.0250 | 0.2003 | False |
| winogrande (merged) | 1267 | 0.0326 | 0.0254 | 0.0381 | False |


# E2 (simulation): complete cells

Columns are shares of replicates in which each gate passes (the gate finds non-invariance for G2a, G2b, G3a, G4a, G4b, the Holm columns and G7; it finds the invariant picture for G3b and G5), with the Monte Carlo standard error. "MH p<.05" and "LR p<.05" are the mean shares of items flagged. CE gap = other-group minus same-group cross-fit cross-entropy in nats, mean over replicates. Cell names: null = gamma 0 (no exposure effect); ref = reference power cells at gamma 0.5, 1, 2 with n models per group; impact = real ability differences, no exposure effect; itemdif = item-level DIF (eta 0.5); cluster = correlated item blocks (rho); common_z, unbal4, asym = QA cells; andersen = cells with the Andersen-type test; g7 = G7 cells (listed with the family sizes). E2 saved CE but not Brier or TVD summaries, and E3 computes rank statistics only, so those two metrics are not available there. The E2 G5 column evaluates the first simulated group (exposure mean about +1), not the balanced-history control of E1.

| cell | reps/target | G2a | G2b | G3a | G3b | G4a | G4b | G5 | MH holm | LR holm | MH p<.05 | LR p<.05 | G7 | CE gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| null_n160_equal_sd1.5_s0.5 | 1000/1000 | 0.000±0.000 | 0.000±0.000 | 0.001±0.001 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.017±0.004 | 0.052±0.007 | 0.035 | 0.053 |  | 0.000 |
| null_n160_lognormal_sd1.5_s0.5 | 1000/1000 | 0.000±0.000 | 0.000±0.000 | 0.001±0.001 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.019±0.004 | 0.109±0.010 | 0.034 | 0.053 |  | -0.000 |
| null_n20_equal_sd1.5_s0.5 | 1000/1000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.135±0.011 | 0.014 | 0.081 |  | -0.000 |
| null_n20_lognormal_sd1.5_s0.5 | 1000/1000 | 0.000±0.000 | 0.000±0.000 | 0.001±0.001 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.148±0.011 | 0.014 | 0.081 |  | -0.000 |
| null_n40_equal_sd1.5_s0.5 | 1000/1000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.003±0.002 | 0.123±0.010 | 0.022 | 0.063 |  | -0.000 |
| null_n40_lognormal_sd1.5_s0.5 | 1000/1000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.003±0.002 | 0.117±0.010 | 0.022 | 0.063 |  | 0.000 |
| null_n80_equal_sd1.5_s0.5 | 1000/1000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.014±0.004 | 0.062±0.008 | 0.030 | 0.056 |  | 0.000 |
| null_n80_lognormal_sd1.5_s0.5 | 1000/1000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.014±0.004 | 0.113±0.010 | 0.029 | 0.056 |  | 0.000 |
| ref_g0.5_n160_equal_sd1.5_s0.5 | 200/200 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.854 | 0.844 |  | 0.077 |
| ref_g0.5_n20_equal_sd1.5_s0.5 | 200/200 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.975±0.011 | 0.975±0.011 | 0.735±0.031 | 0.050±0.015 | 0.905±0.021 | 0.106 | 0.227 |  | 0.070 |
| ref_g0.5_n40_equal_sd1.5_s0.5 | 200/200 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.945±0.016 | 0.860±0.025 | 0.995±0.005 | 0.292 | 0.355 |  | 0.075 |
| ref_g0.5_n80_equal_sd1.5_s0.5 | 200/200 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.995±0.005 | 1.000±0.000 | 1.000±0.000 | 0.587 | 0.595 |  | 0.076 |
| ref_g1.0_n160_equal_sd1.5_s0.5 | 200/200 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.991 | 0.992 |  | 0.287 |
| ref_g1.0_n20_equal_sd1.5_s0.5 | 200/200 | 0.525±0.035 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.010±0.007 | 0.785±0.029 | 1.000±0.000 | 0.408 | 0.581 |  | 0.247 |
| ref_g1.0_n40_equal_sd1.5_s0.5 | 200/200 | 0.865±0.024 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.791 | 0.832 |  | 0.272 |
| ref_g1.0_n80_equal_sd1.5_s0.5 | 200/200 | 0.990±0.007 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.954 | 0.960 |  | 0.281 |
| ref_g2.0_n160_equal_sd1.5_s0.5 | 200/200 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000 | 1.000 |  | 0.910 |
| ref_g2.0_n20_equal_sd1.5_s0.5 | 200/200 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.700±0.032 | 1.000±0.000 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.877 | 0.944 |  | 0.765 |
| ref_g2.0_n40_equal_sd1.5_s0.5 | 200/200 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.985 | 0.990 |  | 0.845 |
| ref_g2.0_n80_equal_sd1.5_s0.5 | 200/200 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.999 | 0.999 |  | 0.886 |
| andersen_g1_n40 | 200/200 | 0.800±0.028 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.005±0.005 | 1.000±0.000 | 1.000±0.000 | 0.783 | 0.827 |  | 0.268 |
| andersen_null_n40 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.135±0.024 | 0.022 | 0.063 |  | 0.000 |
| asym_mu0.3_1.0_g0.0 | 1000/1000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.004±0.002 | 0.106±0.010 | 0.023 | 0.063 |  | 0.000 |
| asym_mu0.3_1.0_g1.0 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.095±0.021 | 0.095±0.021 | 0.000±0.000 | 0.265±0.031 | 0.735±0.031 | 0.132 | 0.189 |  | 0.033 |
| cluster_rho0.4_g0.0 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.110±0.022 | 0.020 | 0.059 |  | 0.000 |
| cluster_rho0.4_g1.0 | 200/200 | 0.775±0.030 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.005±0.005 | 1.000±0.000 | 1.000±0.000 | 0.767 | 0.811 |  | 0.248 |
| cluster_rho0.8_g0.0 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.060±0.017 | 0.018 | 0.054 |  | -0.000 |
| cluster_rho0.8_g1.0 | 200/200 | 0.840±0.026 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.745 | 0.792 |  | 0.232 |
| common_z_g0.0 | 1000/1000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.009±0.003 | 0.119±0.010 | 0.023 | 0.063 |  | -0.000 |
| common_z_g1.0 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.005±0.005 | 0.105±0.022 | 0.021 | 0.063 |  | 0.000 |
| g7_15-15-15-15-15_rho0.0 | 200/200 |  |  |  |  |  |  |  |  |  |  |  | 0.065±0.017 |  |
| g7_15-15-15-15-15_rho0.4 | 200/200 |  |  |  |  |  |  |  |  |  |  |  | 1.000±0.000 |  |
| g7_15-15-15-15-15_rho0.8 | 200/200 |  |  |  |  |  |  |  |  |  |  |  | 1.000±0.000 |  |
| g7_6-6-6-6-6_rho0.0 | 200/200 |  |  |  |  |  |  |  |  |  |  |  | 0.055±0.016 |  |
| g7_6-6-6-6-6_rho0.4 | 200/200 |  |  |  |  |  |  |  |  |  |  |  | 1.000±0.000 |  |
| g7_6-6-6-6-6_rho0.8 | 200/200 |  |  |  |  |  |  |  |  |  |  |  | 1.000±0.000 |  |
| g7_6-8-15-6-8-15-6-8_rho0.0 | 200/200 |  |  |  |  |  |  |  |  |  |  |  | 0.055±0.016 |  |
| g7_6-8-15-6-8-15-6-8_rho0.4 | 200/200 |  |  |  |  |  |  |  |  |  |  |  | 1.000±0.000 |  |
| g7_6-8-15-6-8-15-6-8_rho0.8 | 200/200 |  |  |  |  |  |  |  |  |  |  |  | 1.000±0.000 |  |
| g7_8-8-8-8-8-8_rho0.0 | 200/200 |  |  |  |  |  |  |  |  |  |  |  | 0.055±0.016 |  |
| g7_8-8-8-8-8-8_rho0.4 | 200/200 |  |  |  |  |  |  |  |  |  |  |  | 1.000±0.000 |  |
| g7_8-8-8-8-8-8_rho0.8 | 200/200 |  |  |  |  |  |  |  |  |  |  |  | 1.000±0.000 |  |
| impact_m0.5_n40 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.005±0.005 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.005±0.005 | 0.125±0.023 | 0.023 | 0.064 |  | 0.002 |
| impact_m0.5_n80 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.015±0.009 | 0.105±0.022 | 0.029 | 0.056 |  | 0.001 |
| impact_m1.5_n40 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.115±0.023 | 0.019 | 0.067 |  | 0.012 |
| impact_m1.5_n80 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.005±0.005 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.025±0.011 | 0.190±0.028 | 0.029 | 0.063 |  | 0.012 |
| impact_m1.5_sd1.5_equala_n40 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.010±0.007 | 0.185±0.027 | 0.021 | 0.073 |  | 0.002 |
| impact_m1.5_sd1.5_equala_n80 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.025±0.011 | 0.165±0.026 | 0.029 | 0.069 |  | 0.002 |
| impact_sd1.5_n40 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.005±0.005 | 0.165±0.026 | 0.023 | 0.065 |  | 0.001 |
| impact_sd1.5_n80 | 200/200 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.025±0.011 | 0.160±0.026 | 0.032 | 0.058 |  | 0.001 |
| itemdif_eta0.5_g0 | 200/200 | 0.000±0.000 | 0.960±0.014 | 0.005±0.005 | 1.000±0.000 | 0.995±0.005 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.242 | 0.294 |  | 0.070 |
| itemdif_eta0.5_g1 | 200/200 | 0.990±0.007 | 0.825±0.027 | 1.000±0.000 | 0.970±0.012 | 1.000±0.000 | 1.000±0.000 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.684 | 0.722 |  | 0.311 |
| unbal4_g0.0 | 1000/1000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.000±0.000 | 0.000±0.000 | 1.000±0.000 | 0.002±0.001 | 0.108±0.010 | 0.023 | 0.063 |  | -0.000 |
| unbal4_g1.0 | 200/200 | 0.780±0.029 | 0.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.005±0.005 | 1.000±0.000 | 1.000±0.000 | 0.474 | 0.509 |  | 0.264 |


The 132 main-grid cells with gamma greater than 0 were run for 25 or 50 of their 200 replicates each (85 cells at 50, 47 cells at 25; results in `results/e2/e2_final.md`, too few replicates for rates finer than about 10 percentage points); the 40,000 replicates of the gamma 0 grid were not run. 226 cells were planned and 86,000 replicates; 25,025 were run (replicates are in `results/e2/replicates_raw.tgz`). The planned estimate of 6 to 12 CPU-hours was about 15 times too low (a replicate costs about 7 s on the shared node). The thinned cross-fit (8 splits, 2 item-half draws) and the 999-permutation G7 were used in E2, as the protocol states.

What the complete cells show:
- No-effect cells reject nothing (G2a, G2b, G3a, G4a, G4b at most 0.5% in any cell); G3b and G5 pass in all of them (invariant picture found).
- A pure per-type shift (gamma 1; symmetric reference cells; the asymmetric and common-exposure QA cells have lower power, below) is found by G3a and G4a in 100% of runs and by G2a in 52% to 100% (n 20: 52%, n 40: 87%, n 80 and 160: at least 99%); G2b is 0% there by design (a shift per type leaves within-stratum order unchanged), and G5 passes in at most 1% (it detects the shift).
- Item-level DIF inside the strata with no exposure effect (itemdif, gamma 0) is found by G2b (96%) and G4a (99.5%), not by G2a (0%) or G3a (0.5%); G4b fails in all runs (the gap is not a shift per type), as the plan reads it.
- With weakly different group exposures (asymmetric means 0.3 and 1.0, gamma 1) power is low: G4a 9.5%, G2a and G3a 0%. D3 at step 1000 cannot be told apart from invariance on that evidence alone, but its observed gap (0.010, upper limit 0.013) is far below the 0.07 to 0.08 nats that gamma 0.5 gives, which is detected in at least 97.5% of runs.
- G7 (the family permutation test) has size 5.5% to 6.5% and power 100% when item-level correlation rho is 0.4 or more, for the four family-size patterns tried (6x5 families, 15x5, 8x6, mixed).
- Tier counts: tier 0 (no-effect and reference cells) 10,400 of 10,400; tier 1 (QA, Andersen, G7 cells) 9,200 of 9,200; tier 2 (main grid, gamma greater than 0) 5,425 of 26,400; tier 3 (main grid, gamma 0) 0 of 40,000.

# Independent recompute

A second agent in a separate run, given only PROTOCOL.md and the saved matrices (not the executor's code), wrote its own code (`independent_recompute/recompute.py`, notes in `RECOMPUTE.md`) and reproduced for the three primary settings:

| | G2a r_x | G2a c | G3a / G3b ratio | G4a CE gap | verdicts |
|---|---|---|---|---|---|
| D1 3000 | -0.7193 (executor -0.7197) | 0.9182 (0.9192) | 793.99 / 0.604315 (identical) | 0.4675 (0.4672) | identical |
| D2 3000 | -0.3412 (-0.3434) | 0.8279 (0.8308) | 73.4377 / 0.409329 (identical) | 0.3000 (0.2999) | identical |
| D3 1000 | 0.5878 (0.5932) | 0.6595 (0.6646) | 0.7774 / 0.132656 (identical) | 0.00956 (0.00956) | identical |

The small differences in the Spearman values come from float round-off: the second agent's item means broke ties that are exact ties; with integer counts (`independent_recompute/tiecheck.py`) the values agree with the executor's to 6 digits. The second agent's G4a used its own Rasch EM and its own random item halves. Limits: the same model family wrote both analyses (separate runs, separate code, no shared files); the independent recompute covers G2a, G2b, G3a, G3b and G4a of the three primary settings, not G4b, G5, DIF, E2 or E3.

# Deviations and limits

- E2 is partial (above). E1 and E3 use the full settings of the protocol amendments; where the code differs from the frozen text, the QA section lists it.
- No Andersen conditional likelihood (marginal-likelihood version only).
- G7 has one family pair (Qwen, Yi); no release-date split; no Rasch tree; H8 (GPU) not run; G6b not evaluated.
- D3 has no stratum-level repository metrics at step 0 (cell counts used).
- Repeated low Rasch difficulty values (about -2 in the D1 plot; finite prior-regularised estimates, the Gaussian prior has no hard bound) arise for items nearly all models answer correctly; the rank gates use item accuracy directly, the CE gates use the posterior predictive without clipping.
- G2a, G3a are aggregate-informed (the plan author had seen aggregate accuracies); G2b, G3b, G4, G5, G7 are prospective (item-level data were opened only after the freeze).
- Result QA is done: Codex CLI, gpt-6-astra, ultra effort, Vals account, 11 Dec 2026 12:15 to 12:36 PM, read-only on commit 72a4b7c6; report in QA_astra_ultra_11Dec2026.md, fixes in commit c2e77113 (see the QA section above).
- Known leftovers: code/summarize_e3.py still writes the merged-lineage rows with an unescaped pipe, so a regenerated results/e3/e3_tables.md renders those 26 rows in the wrong columns (the committed tables were corrected by hand); the D3 step-1000 G4b cell is "not testable (G4a fails)" only in the committed tables, not in the generator.

# Reproduce

`code/` holds the analysis (irt_core.py, gates.py, sim.py, run_e2.py, aggregate_e2.py, e1_checkpoints.py, e3_wild.py, figures.py, verify.py, summarize_e1.py, summarize_e3.py), `tests/` (pytest, 6 pass), `lean/` (Lean 4, no sorry, axioms listed), `data/matrices/` (saved response matrices, 40 models x items per group and checkpoint), `results/`, `figures/` (grid on). `python3 -B code/verify.py .` (run from the experiment root) recomputes the primary G2 and G3 from the matrices and compares to the saved results to 1e-9; `ARTIFACT_SHA256.json` holds the SHA-256 of every artifact. E1: `python3 e1_checkpoints.py run OUT 8` (after `build`), E3: `python3 e3_wild.py PARQUET SCRIPTS FAMILY_JSON OUT`, E2: `python3 run_e2.py OUT WORKERS HOURS 3`, then `aggregate_e2.py`.

## QA by Codex GPT-6 Astra ultra (11 Dec 2026), and what changed

Reviewer: Codex CLI, model gpt-6-astra, ultra effort, Vals account (brando@vals.ai Pro), read-only on a fresh clone of commit 72a4b7c6, no network, CPU only. Orchestration, checks and fixes: Claude Code, claude-sonnet-5-5 (ub9sc, headless). Full report: [QA_astra_ultra_11Dec2026.md](QA_astra_ultra_11Dec2026.md) (paths inside it point at the reviewer's clone).

Bottom line: every headline number reproduces (CE, Brier, gate decisions, the 756 E1/E2 reported entries, 194/194 hashes, 6/6 pytest, E3 counts), no gate decision flips. Findings: 1 HIGH, 14 MEDIUM, 5 LOW. Fixed in this commit: wording and labels (F01, F04 to F07, F09 to F11, F14 to F20). Declared in Protocol Amendment 4 (code differs from the frozen text): F02, F03, F09, F10, F11, F12, F13. Unfixable here: F13 (WILD response matrices and the Experiment 71 loader are not in the repo, so the per-matrix E3 statistics cannot be regenerated from this checkout), F12 (pre-analysis timing of the amendments is self-reported).

Primary scores (CE, Brier = RPS, TVD first; correlations are secondary):

| set | CE gap (nats) | Brier gap | TVD gap, 5-model-block mean (as reported) | TVD gap, full 20-model test split (written definition) |
|---|---|---|---|---|
| D1 step 3000 | 0.467150 [0.431813, 0.502488] | 0.124606 | 0.153945 | 0.176382 |
| D2 step 3000 | 0.299906 [0.265065, 0.334747] | 0.081604 | 0.103372 | 0.129450 |
| D3 step 1000 | 0.009559 [0.006326, 0.012793] | 0.003037 | 0.003559 | 0.005639 |

Checked by me against the code or data before editing: F01 (gates.py applies the absolute value inside each seed block), F05 (e1_checkpoints.py: D2 and D3 strata are S_iso versus S_comp), F06, F16, F17, F18, F19, F20. The other findings are accepted from the reviewer's recomputation and were not re-derived here. Both models are from the same lab family as the executor, so this is a second reading, not a human audit.
