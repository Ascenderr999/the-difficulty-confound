# Independent recompute of Experiment 31 gates (second analyst)

Inputs: PROTOCOL.md (sections A-C, amendments 1-2) and matrices/*.npz only. Code: recompute.py (numpy/scipy). Mid-rank Spearman. Jackknife = leave-one-seed-block-out, SE = sqrt((n-1)/n * sum (theta_i - mean)^2), n=8, t(0.975,7)=2.36462, interval = full-data point estimate +/- t*SE.

Commands: `python3 -m venv venv --system-site-packages; venv/bin/pip install numpy scipy`; `venv/bin/python recompute.py` (G2, G3; 4.5 s); `venv/bin/python recompute.py --g4only --procs 4` (G4a, all 70 ordered splits x 5 item-half draws x both halving directions; 30 min 16 s wall on 4 cores; 541 / 692 / 580 s for D1 / D2 / D3). Stratum labels in the npz are 0/1 (D1: 936/936; D2 and D3: 1440/1440), used as given.

## D1_c3000  (lowest .1 vs highest .9)

### G2 (pooled and within stratum); cells: estimate [lower, upper 95% jackknife]

| set | r_x | r_w1 | r_w2 | c | D = r_x - 0.5c | r_x/c |
|---|---|---|---|---|---|---|
| pooled | -0.719347 [-0.748723, -0.689972] | 0.915692 [0.890721, 0.940664] | 0.920623 [0.906837, 0.93441] | 0.918154 [0.901829, 0.93448] | -1.17842 [-1.2121, -1.14475] | -0.783471 [-0.813237, -0.753705] |
| stratum_0 | 0.275424 [0.22015, 0.330698] | 0.496855 [0.295381, 0.69833] | 0.730095 [0.697449, 0.762742] | 0.602289 [0.473908, 0.730669] | -0.0257201 [-0.0974147, 0.0459745] | 0.457296 [0.33105, 0.583542] |
| stratum_1 | 0.279072 [0.236452, 0.321692] | 0.727221 [0.658695, 0.795747] | 0.488457 [0.384813, 0.592101] | 0.596 [0.526791, 0.665209] | -0.0189281 [-0.0776748, 0.0398185] | 0.468241 [0.367889, 0.568594] |

G2a pass: **True** (D point -1.17842, upper limit -1.14475).  
G2b pass: **True** (stratum_0: True, lower r_x 0.22015, upper r_x/c 0.583542; stratum_1: True, lower r_x 0.236452, upper r_x/c 0.568594).  
Full-data splits: 70; leave-one-out splits per fold: 140.

### G3 (all five mixtures; sums over all 5 x J cells)

| SS_s | SS_g | SS_gs | SS_i(s) | SS_gi(s) | total |
|---|---|---|---|---|---|
| 0.0813846 | 3.72728 | 64.6188 | 52.9727 | 32.0122 | 153.412 |

G3a: SS_gs - 2 SS_s = 64.456 [54.6569, 74.2551]; SS_gs/SS_s = 793.992; pass: **True**.  
G3b: SS_gi(s)/SS_i(s) = 0.604315 [0.569318, 0.639311]; pass (upper < 0.25): **False**.

### G4a (stretch, DONE: own EM Rasch; full 70 splits x 5 draws x 2 halving directions)

Mean CE_same 0.183387, mean CE_other 0.650885 nats. Gap (other minus same), mean over 8 test blocks = 0.467498 [0.432135, 0.502861] (SE 0.0149548); exact sign-flip p (256 flips, two-sided) = 0.0078125; pass (>= 0.05 and lower > 0): **True**.  
Per-block g_b: 0.508302, 0.447921, 0.466973, 0.519972, 0.382244, 0.470419, 0.48628, 0.457874.  
Per test group: test_group_0.10: 0.471479 [0.423496, 0.519462]; test_group_0.90: 0.463517 [0.427212, 0.499822].  Non-converged fits: 0 of 140 (mean cycles 36.2857, max 123).

## D2_c3000  (lowest .1 vs highest .9)

### G2 (pooled and within stratum); cells: estimate [lower, upper 95% jackknife]

| set | r_x | r_w1 | r_w2 | c | D = r_x - 0.5c | r_x/c |
|---|---|---|---|---|---|---|
| pooled | -0.341247 [-0.428059, -0.254436] | 0.837808 [0.802863, 0.872752] | 0.818074 [0.761873, 0.874274] | 0.827882 [0.792599, 0.863164] | -0.755188 [-0.856465, -0.653911] | -0.412193 [-0.508487, -0.3159] |
| stratum_0 | 0.465662 [0.416321, 0.515004] | 0.48555 [0.433096, 0.538004] | 0.724124 [0.687472, 0.760777] | 0.592958 [0.562465, 0.62345] | 0.169184 [0.120084, 0.218283] | 0.785322 [0.690754, 0.879889] |
| stratum_1 | 0.288898 [0.102323, 0.475473] | 0.749397 [0.687067, 0.811728] | 0.566644 [0.424368, 0.708919] | 0.651645 [0.559177, 0.744113] | -0.0369247 [-0.259703, 0.185854] | 0.443336 [0.0669317, 0.819741] |

G2a pass: **True** (D point -0.755188, upper limit -0.653911).  
G2b pass: **True** (stratum_0: True, lower r_x 0.416321, upper r_x/c 0.879889; stratum_1: True, lower r_x 0.102323, upper r_x/c 0.819741).  
Full-data splits: 70; leave-one-out splits per fold: 140.

### G3 (all five mixtures; sums over all 5 x J cells)

| SS_s | SS_g | SS_gs | SS_i(s) | SS_gi(s) | total |
|---|---|---|---|---|---|
| 0.957952 | 10.7516 | 70.3498 | 105.876 | 43.3379 | 231.273 |

G3a: SS_gs - 2 SS_s = 68.4339 [47.953, 88.9147]; SS_gs/SS_s = 73.4377; pass: **True**.  
G3b: SS_gi(s)/SS_i(s) = 0.409329 [0.341635, 0.477022]; pass (upper < 0.25): **False**.

### G4a (stretch, DONE: own EM Rasch; full 70 splits x 5 draws x 2 halving directions)

Mean CE_same 0.216599, mean CE_other 0.51657 nats. Gap (other minus same), mean over 8 test blocks = 0.299971 [0.26512, 0.334823] (SE 0.0147386); exact sign-flip p (256 flips, two-sided) = 0.0078125; pass (>= 0.05 and lower > 0): **True**.  
Per-block g_b: 0.275881, 0.321259, 0.370547, 0.28954, 0.342408, 0.272661, 0.284579, 0.242895.  
Per test group: test_group_0.10: 0.321359 [0.293875, 0.348843]; test_group_0.90: 0.278583 [0.226178, 0.330989].  Non-converged fits: 0 of 140 (mean cycles 29.5929, max 193).

## D3_c1000  (lowest .1 vs highest .9)

### G2 (pooled and within stratum); cells: estimate [lower, upper 95% jackknife]

| set | r_x | r_w1 | r_w2 | c | D = r_x - 0.5c | r_x/c |
|---|---|---|---|---|---|---|
| pooled | 0.587827 [0.540738, 0.634916] | 0.6912 [0.649733, 0.732668] | 0.629252 [0.542121, 0.716384] | 0.659499 [0.603746, 0.715252] | 0.258077 [0.215797, 0.300357] | 0.891323 [0.807897, 0.974749] |
| stratum_0 | 0.607925 [0.554708, 0.661142] | 0.676973 [0.633079, 0.720867] | 0.610976 [0.517635, 0.704317] | 0.643128 [0.575133, 0.711124] | 0.286361 [0.244698, 0.328023] | 0.945262 [0.85542, 1.0351] |
| stratum_1 | 0.601829 [0.553078, 0.650581] | 0.690782 [0.651126, 0.730438] | 0.646359 [0.563629, 0.729089] | 0.668201 [0.624303, 0.7121] | 0.267729 [0.220145, 0.315312] | 0.900671 [0.813192, 0.98815] |

G2a pass: **False** (D point 0.258077, upper limit 0.300357).  
G2b pass: **False** (stratum_0: False, lower r_x 0.554708, upper r_x/c 1.0351; stratum_1: False, lower r_x 0.553078, upper r_x/c 0.98815).  
Full-data splits: 70; leave-one-out splits per fold: 140.

### G3 (all five mixtures; sums over all 5 x J cells)

| SS_s | SS_g | SS_gs | SS_i(s) | SS_gi(s) | total |
|---|---|---|---|---|---|
| 1.14045 | 1.13525 | 0.886584 | 110.623 | 14.6749 | 128.461 |

G3a: SS_gs - 2 SS_s = -1.39431 [-2.02808, -0.760538]; SS_gs/SS_s = 0.777401; pass: **False**.  
G3b: SS_gi(s)/SS_i(s) = 0.132656 [0.109877, 0.155436]; pass (upper < 0.25): **True**.

### G4a (stretch, DONE: own EM Rasch; full 70 splits x 5 draws x 2 halving directions)

Mean CE_same 0.18635, mean CE_other 0.195907 nats. Gap (other minus same), mean over 8 test blocks = 0.00955756 [0.00637102, 0.0127441] (SE 0.00134759); exact sign-flip p (256 flips, two-sided) = 0.0078125; pass (>= 0.05 and lower > 0): **False**.  
Per-block g_b: 0.0106074, 0.00760238, 0.0127148, 0.00494821, 0.0147398, 0.0127562, 0.00427335, 0.00881826.  
Per test group: test_group_0.10: 0.0120285 [0.00727317, 0.0167839]; test_group_0.90: 0.00708657 [0.00268678, 0.0114864].  Non-converged fits: 0 of 140 (mean cycles 22.2857, max 60).

## Not done
- G4b (stratum-specific cross-fit), G5, 2PL, H1, DIF/Andersen tests, E2/E3: not attempted (outside the requested task). G3 noise-floor correction (descriptive only): not done. The Rasch fit was only sanity-checked (converged, Spearman of b with item score about -0.999 on one fit), not unit-tested against finite differences.
- G4a item-half draws use my own streams (SeedSequence([20261211, 31, split_index])), so they will not match the original draws exactly.

## Ambiguities and the reading chosen
1. SS convention (G3): sums over all G x J cells of the balanced nested decomposition; the five parts add to the total exactly (checked). Pass/fail of G3a is invariant to a constant rescaling (mean squares vs sums), but the numeric SS_gs - 2 SS_s and its limits scale with the convention; the G3b ratio does not.
2. Jackknife point estimate is the full-data statistic (70 splits); SE from the 8 leave-one-block-out statistics (each averaged over 140 ordered 3-v-3 splits). The ratio r_x/c is jackknifed as a ratio of the averages in each fold.
3. G2 within-stratum Spearman: ranks recomputed within the stratum's items; mid-rank ties (heavy ties near ceiling).
4. 3-v-3 splits inside the 7 remaining blocks: side 1 = any 3 of 7, side 2 = any 3 of the remaining 4 (35 x 4 = 140); r_w1 and r_w2 use the same pairs.
5. G2a pass read as D <= 0 and upper 95% limit < 0 (section C), equivalent to the plan text r_x <= 0.5c; no alternative reading changes the outcome here. D3 is labelled secondary/descriptive in the plan but the task named it a primary setting.
6. G2b: both strata must have lower limit of r_x > 0 and upper limit of r_x/c < 0.9 (ratio of averages, own jackknife).
7. G4 gap: g_b pools both test directions (test group .1 and test group .9) with equal weight; per-group values are also given. It averages over the splits where b is on the test side (35 of 70), the 5 models of b, both halving directions and 5 draws; the same item halves are used for the same-group and other-group fits (paired).
8. Rasch EM details the protocol leaves open: b starts at half the (negative) logit of item mean, centred; sigma starts at 1; sigma M-step = exact moment match of the discretised 41-node density to the expected ability second moment; 8 Newton steps per cycle with fixed expected counts; convergence on max |delta b| < 1e-6 (pre-centring b); centring only at the end. Test-model ability posterior uses node weights N(0, sigma^2) with the CENTRED fitted b (literal reading). This is immaterial with hundreds of half-A items per model; the variant with uncentred b was not run.
9. CE = mean over model x half-B items; the complement probability computed as sum_q post_q sigmoid(b - theta_q).
10. D3 values near the G4a threshold: the gap (0.00956) is far below 0.05, so the pass/fail does not depend on these choices.
