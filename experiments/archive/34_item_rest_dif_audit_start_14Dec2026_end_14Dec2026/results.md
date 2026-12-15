**Follow-up:** [Cross-history prediction and seed sensitivity](TRANSFER.md) finds that the D3 example below clears the cutoff in only 3 of 8 seed deletions.

# Item-rest scoring and paired inference on Experiment 31

Excluding each tested response from its matching score leaves the terminal Mantel–Haenszel (MH) Holm counts unchanged at **430, 205 and 0** for D1, D2 and D3. Replacing the asymptotic itemwise reference with a paired seed-block max-statistic reference on the same item-rest statistic yields **54, 47 and 1** flags under its own sharp null. These are different inferential procedures, so the second set should be reported alongside the first rather than substituted silently. Both the reference distribution and multiplicity correction change, so this contrast cannot isolate a seed-block effect.

![Terminal item counts and the D3 case](terminal_dif_audit.png)

## Data and methods

The analysis uses committed item correctness matrices for history 0.10 versus 0.90. Both histories contain 40 models over eight paired seed blocks and five widths per seed. Each model answers the same held-out items (D1 has 1,872 and D2/D3 have 2,880). D1/D2 terminal evaluations are at step 3,000. D3 is the heterogeneous-pretraining dataset, with terminal evaluation after 1,000 balanced updates. Every matrix was SHA-256-checked against the original receipt.

The legacy matching score sums retained responses. The item-rest score subtracts the tested response when it is retained, including during the first pass. MH re-forms five quantile bins per item, with ties assigned according to the original right-side rule. The logistic likelihood-ratio model retains the implementation's continuous, standardized score and weak-ridge convention. Both retain the original MH purification threshold (0.01), one reevaluation and the keep-all fallback below ten anchors. Every legacy item p-value was checked against the original code to absolute tolerance 1e-7.

For the paired reference, swap the two histories as complete five-width sets within each chosen seed block. Enumerate all 256 choices. Recompute both purification passes for each choice and compare each observed MH statistic to the permutation maximum over all items in that dataset. Higher counts mean more flags at the selected threshold. The exact p-values use the complete finite assignment distribution, so there is no Monte Carlo confidence interval. Validity is conditional on the sharp paired-exchangeability null. Correlation across widths, coarse p-value resolution, conditioning on these fixed items, and the distinction between a sharp global-null calibration and strong error control under partial nulls matter for interpretation.

## Results

Counts are numbers of held-out items. “Nominal changed” counts gained plus lost flags at p < 0.05, across MH and logistic regression separately. “Holm” is within dataset/checkpoint and method at 0.05. For changed counts, the corrected analysis was compared against the published implementation.

| Set | Checkpoint | Items | MH nominal changed | Logistic nominal changed | MH Holm, legacy → rest | Logistic Holm, legacy → rest | Paired MH max-statistic flags |
|---|---:|---:|---:|---:|---:|---:|---:|
| D1 | 300 | 1,872 | 9 | 13 | 296 → 296 | 440 → 441 | — |
| D1 | 1,000 | 1,872 | 4 | 1 | 931 → 931 | 1,166 → 1,165 | — |
| D1 | 3,000 | 1,872 | 2 | 2 | 430 → 430 | 831 → 834 | 54 |
| D2 | 300 | 2,880 | 10 | 29 | 521 → 521 | 877 → 871 | — |
| D2 | 1,000 | 2,880 | 17 | 2 | 1,158 → 1,158 | 1,652 → 1,652 | — |
| D2 | 3,000 | 2,880 | 2 | 38 | 205 → 205 | 859 → 859 | 47 |
| D3 | 0 | 2,880 | 0 | 2 | 1,924 → 1,924 | 2,315 → 2,316 | — |
| D3 | 100 | 2,880 | 0 | 2 | 118 → 118 | 474 → 474 | — |
| D3 | 300 | 2,880 | 0 | 13 | 2 → 2 | 49 → 50 | — |
| D3 | 1,000 | 2,880 | 0 | 18 | 0 → 0 | 1 → 1 | 1 |

The largest change in *which* items were nominally flagged was 38 logistic tests in D2 at step 3,000 (14 gained, 24 lost). Equal aggregate counts can also conceal changes in identities. The per-item CSVs record both cases.

### A traceable D3 exception

The only item passing the terminal D3 paired maximum cutoff is ID **100295**, exact adjusted p = **0.03125**. The source metadata resolve it to design cell `(0,0)`, **105 + 860 = 965**, with zero decimal carries. The paired accuracy gap (0.90 minus 0.10) drops from **26/40 = 65.0 percentage points** at the starting checkpoint (33/40 vs 7/40) to **11/40 = 27.5 points** at step 1,000 (36/40 vs 25/40). These are descriptive accuracy differences on a selected held-out item. The terminal raw counts by width show that the two largest widths both scored 8/8 under each history. Remaining raw differences occur at width 32 (4/8 vs 1/8), 64 (8/8 vs 2/8) and 96 (8/8 vs 6/8).

The `(0,0)` cell belongs to the same experimental mixture regime as `(1,1)`. A higher mixture share therefore changes exposure to no-carry examples as well. The case illustrates why a shift between these regimes cannot be read as a monotone effect of carry-chain length. The selected example is explanatory and does not estimate the prevalence of this behavior on new tasks.

## Boundaries of this result

The ten contrasts are comparisons of existing synthetic addition checkpoints. The case-level rates are conditional on the original item and seeds. The analysis does not modify or re-estimate G2–G5, the archived Andersen-type statistic, or the WILD real-model analysis. There was no retrospective cutoff tuning.
