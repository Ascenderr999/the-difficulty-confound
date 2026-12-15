# When does direction improve prediction across training histories?

Experiment 31 found that the training regime accounts for much of the difficulty shift, yet within-regime differences remain. Can information about a particular sum under extreme histories help predict its accuracy change between two intermediate histories?

**The answer depends on training time.** In D2 at step 300, adding the size and direction of the extreme gap to pooled accuracy reduces held-out mean squared error (MSE) from 0.04860 to 0.03642, a 25.07% reduction. Even with the size already available, direction buys another 4.53% relative to that stronger baseline. Both comparisons improve in all eight held-out seeds. At step 1,000 magnitude still helps, but the incremental gain from direction is −0.10%. By step 3,000 the combined gain is 5.01% and the direction increment is effectively zero. D1 shows a smaller early effect. D3 finishes with no clear gain. This is a retrospective prediction exercise on fixed addition items.

![Held-out prediction errors across checkpoints](transfer.png)

## Holdouts and baselines

- Use all 50 SHA-256-verified Experiment 31 matrices. D1 has 1,872 items and D2 and D3 each have 2,880. At each checkpoint, omit one seed across all five histories and five widths. The target is the held seed's proportion correct at the higher intermediate mixture minus its proportion at the lower one, averaged over widths (0.70 vs 0.30 for D1, 0.80 vs 0.20 otherwise). For D3, mixture refers to pretraining before balanced adaptation.
- Additionally hold out all inner labels for one answer class at a time, grouping sums by integer answer modulo five. Every expression with the same answer stays together. Fit on the other four classes using the seven remaining seeds' average inner contrast. Inputs for each evaluated expression are its measured accuracies at 0.10, 0.50 and 0.90 on those seven seeds. This tests transfer to unseen seed and inner labels. It requires outer measurements on the same items and cannot forecast entirely unseen problems from their digits alone.
- Fit ordinary least squares separately in two D1 strata or four D2/D3 carry cells. Let b be balanced accuracy (mixture 0.50), m the mean of the two extreme accuracies and d their 0.90 minus 0.10 difference. The pooled model uses an intercept, b and m through degree three, and b times m. Add |d|, then d. The latter allows unequal slopes on either side of zero. Also fit b only through degree three and pooled plus d alone. No clipping or hyperparameter search. NumPy least squares and SciPy pivoted QR agree within 1e−8 on all full-width predictions.
- Average squared prediction error over test items and seeds. Zero is best. The target ranges from −1 to 1 and predictions are unbounded. Gain is 100 × (baseline MSE minus extended MSE) / baseline MSE. Gains use different denominators and do not add. Intervals resample eight paired fold losses with replacement 20,000 times, keeping fitted predictions fixed. These descriptive 95% percentile intervals omit retraining uncertainty and folds share training data. They are not confirmatory tests. The delete-one checks refit each model from scratch.

## All checkpoints

| Dataset | Step | Both vs pooled, % [95%] | Direction vs magnitude, % [95%] | Direction wins / 8 |
|---|---:|---:|---:|---:|
| D1 | 300 | 13.35 [11.62, 14.72] | 1.43 [0.89, 2.01] | 8 |
| D1 | 1000 | 6.90 [4.76, 8.79] | -0.10 [-0.35, 0.13] | 4 |
| D1 | 3000 | -0.12 [-0.57, 0.24] | 0.00 [0.00, 0.00] | 0 |
| D2 | 300 | 25.07 [22.55, 27.81] | 4.53 [3.74, 5.21] | 8 |
| D2 | 1000 | 20.96 [15.25, 25.73] | -0.10 [-0.25, 0.03] | 4 |
| D2 | 3000 | 5.01 [1.65, 8.24] | 0.00 [-0.05, 0.05] | 3 |
| D3 | 0 | 13.93 [11.36, 15.79] | -0.03 [-0.10, 0.03] | 4 |
| D3 | 100 | 9.33 [7.24, 11.36] | 0.15 [-0.03, 0.31] | 6 |
| D3 | 300 | 3.28 [2.01, 4.48] | 0.29 [-0.06, 0.65] | 6 |
| D3 | 1000 | -0.06 [-0.54, 0.54] | -0.10 [-0.36, 0.21] | 4 |

A win requires a decrease greater than 1e−12 in fold MSE for the direction comparison. D1 at step 3,000 has eight ties at this precision.

## What survives stress tests?

**Early D2.** Omitting each width in turn leaves a 2.00–6.09% incremental gain from direction, with all eight seeds improving in every width deletion. Removing one seed entirely and repeating the cross-fit on the other seven gives 4.12–5.21%. A possible explanation for the later decline is sign redundancy. Among items with a nonzero outer gap, the fraction opposite their carry cell's majority sign drops from 7.91% at step 300 to 1.82% at 1,000 and 1.02% at 3,000. These are descriptive full-data counts. No knowledge of these signs enters fold construction. The pattern does not identify a causal mechanism.

**Weaker comparator.** Before holding out answer classes, a cell-specific cubic of balanced accuracy plus the signed gap reduced D2 step-300 MSE by 27.59% against the cubic alone. Shuffling the outer gap within cell and exact balanced score on the training seeds gave at most 0.33% gain over 100 repetitions. This control belongs to the simpler analysis only. Its raw per-item inner training mean baseline is also recorded. The stronger comparison above controls for pooled extremes and withholds inner labels by answer.

**The earlier D3 example is fragile.** For 105 + 860 the raw high-minus-low difference remains positive (25.7–31.4 percentage points) after each seed deletion. Only 3 of 8 recomputed maximum tests pass 0.05, with adjusted values from 0.015625 to 0.484375 across 128 assignments each. This selected example cannot support a general persistence claim. In the full D3 terminal prediction test the combined gain is −0.06%. Equality remains unestablished.

## Evidence and scope

[Strict comparisons and width deletions](results/strict.csv) · [Simpler comparisons and shuffle control](results/transfer.csv) · [Seed losses](results/folds.csv) · [D3 influence](results/influence.csv)

The extension was designed after inspecting the endpoint audit. No independent replication or new model training was performed. Results are conditional on this benchmark and these specifications. No original gate is changed. A useful independent follow-up would freeze the three nested predictors and evaluate the early-to-late direction change on fresh seeds with the checkpoint schedule fixed in advance.

The companion G6a numerical check tests 32 seeded shared-exposure matrices, preserving logits and likelihood under the effective-difficulty transformation. Row-varying exposure breaks that specific transformation in the negative control. This does not prove identification in the general case. The upstream Lean source was not recompiled.
