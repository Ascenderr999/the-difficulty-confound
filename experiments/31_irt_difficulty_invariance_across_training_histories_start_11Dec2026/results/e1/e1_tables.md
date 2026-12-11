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
