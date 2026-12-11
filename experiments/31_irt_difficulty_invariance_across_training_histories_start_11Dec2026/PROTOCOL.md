# PROTOCOL: Experiment 31, IRT invariance of item difficulty across training histories

Frozen 11 Dec 2026 (America/Los_Angeles), before any `test_*.npz` or Experiment 71 result file was opened.
Experiment number: 31 (Experiment 29 is taken by `29_cosine_decay_vs_constant_alpha_elasticity_start_03Dec2026`, which exists on the skampere1 checkout of another task and is not yet on `main`; 30 is reserved for the real-LLM g2/g3 track). I checked `origin/main` and `~/agent-sync` for 30 and 31 on 11 Dec 2026 at about 08:45 PST and found no claim.
Folder: `experiments/31_irt_difficulty_invariance_across_training_histories_start_11Dec2026/`.

## Who runs it, with what
- Executor of Steps 0 to 6: ub9sc ("ultimate brando9 scalable coworker"), Brando Miranda's assistant; commands run on skampere1 (CPU only, no GPU, no paid API, no model call in any gate).
- Plan QA (done 11 Dec 2026): Gemini 4 Carbon high through agy CLI 1.5.17 (see section 6 of the plan Doc).
- Independent recompute: NOT written by the executor; a second agent in a separate run, from this file and the saved matrices only (Step 6). Result QA: Vals Codex Astra ultra, a separate task. [Updated 11 Dec 2026 after the QA: done, Codex CLI gpt-6-astra ultra, see QA_astra_ultra_11Dec2026.md and Amendment 4.]

## Disclosure of what was read before this freeze
- The plan author (an earlier run of the same assistant, 7 Dec 2026) read the per-mixture, per-stratum aggregate accuracies in the repository (`accuracy_summary.csv`, `cell_test_metrics.csv`) before writing the predictions. So G2a and G3a/G3b are aggregate-informed confirmations; G2b, G3b-item-level, G4, G5 and G7 depend on item-level data nobody has opened and are fully prospective.
- No item-level analysis happened before this commit. In this run I read only folder listings, README, DATA_DICTIONARY and PROTOCOL files, `heldout_items.npz` item metadata (`a`, `b`, `carry`, `cell`, ids; no accuracy), the Experiment 71 scripts (code, no results), and the list of the 65 model names in the WILD parquet (names only, no scores; its SHA-256 matched `a05b82039576b994143f4fc2660dd2f2765099e0442315a18a84c3a945cd4aca`).

## Step 0 freeze additions (decisions the plan left open; frozen with the plan)
These fill gaps; none changes a hypothesis, gate threshold, metric order or data role in the plan below. Where this section is more specific than the plan text, this section governs.

### A. Data roles, groups, strata, contrasts
- Item metadata facts read before the freeze (no accuracy): D1 `carry` takes values 0 and 2 (936 test items each, 117 answers x 8 per stratum); D2 and D3 `carry` takes values 1 and 2 (1,440 each) and `cell` takes values 0,1,2,3 (720 each); all items have a <= b and no item pair (a,b),(b,a) occurs among test items, so item halves need no twin rule.
- Item stratum. D1: stratum = `carry` (0 = no-carry, 2 = two-carry). D2 and D3: stratum = regime, S_iso = cells {1, 2} (single carries), S_comp = cells {0, 3} (no carry or composed two-carry); the data check must confirm that this equals `carry` = 1 versus 2, and stops otherwise.
- Group = mixture q (D1 and D2) or pretraining history q_pre (D3). A model is one (seed, width) pair; a seed block = the 5 widths of one seed (8 blocks per group). Seed IDs: D1 2101 to 2808, D2 6101 to 6808, D3 7101 to 7808 (block index 1 to 8 = the order of the seed list). Block index k of every group in a dataset shares the seed ID, hence the warm start.
- D1: mixtures .1 .3 .5 .7 .9, checkpoints 300, 1000, 3000 (primary 3000), 1,872 items. D2: mixtures .1 .2 .5 .8 .9, checkpoints 300, 1000, 3000 (primary 3000), 2,880 items. D3: pretraining histories q_pre .1 .2 .5 .8 .9, checkpoints 0, 100, 300, 1000 of balanced post-training (primary 1000; the grouping is q_pre; the contrast is q_pre = .1 versus .9), 2,880 items.
- Primary two-group contrast in every dataset: lowest versus highest group (.1 versus .9) at the primary checkpoint. Balanced group for G5: .5. G3 uses all five groups. Earlier checkpoints and all other ordered pairs are secondary and labelled so.
- Correct = prediction equals a + b at item_id.

### B. Estimation
- Rasch (1PL) marginal maximum likelihood by EM with the ability density on 41 fixed nodes from -8 to 8 (spacing 0.4), weights proportional to N(0, sigma^2) and normalised, sigma estimated in EM (start 1), ability mean fixed at 0; N(0, 2^2) prior on every b (MAP in the M-step, Newton, at most 8 steps per item per cycle); b centred to mean 0 after convergence (inside each stratum in the stratum-specific model). EM stops when the largest change in any b is below 1e-6 or after 500 cycles; non-convergence is reported.
- Stratum-specific-ability model: the items of each stratum are fitted by an independent Rasch fit as above (ability sd free per stratum); this equals one ability per item type and b centred inside each stratum.
- 2PL (secondary): ability N(0,1) fixed; log a_j ~ N(0, 0.5^2), b_j ~ N(0, 2^2) priors; Newton per item; b centred to mean 0.
- Ability of a test model: posterior over the 41 nodes given its responses on half A (the posterior uses the fitted b and sigma of the fit set); a cell on half B is scored by the posterior predictive probability sum_q post_q * sigmoid(theta_q - b_j) (and the complement 1 - that, computed as a sum of positive terms), so no clipping is used. The stratum-specific model uses one posterior per item type, from the half-A items of that type.
- Item halves: random split of the items inside each item type into halves of equal size; both directions (A to B and B to A); 5 random draws per split.
- Metrics per held-out cell: CE (nats), Brier, TVD (mean over items of |mean predicted probability - mean observed correctness| over the test models), as in 4.3.
- Seeds: base entropy 20261211; every random stream is `numpy.random.SeedSequence([20261211, stage, ...])`.

### C. Cross-group and cross-fit statistics
- Ordered splits: S is a subset of 4 of the 8 seed IDs (70 ordered splits). Side 1 = blocks in S, side 2 = the other 4.
- G2: item accuracy of group g on blocks B = mean correctness over the models of those blocks. r_x(S) = Spearman(acc_{g1,S}, acc_{g2,S^c}); r_wg(S) = Spearman(acc_{g,S}, acc_{g,S^c}) (disjoint seeds). Averages over the 70 ordered splits first: r_x, r_w1, r_w2; then c = sqrt(r_w1 r_w2) (a negative product makes the gate "not testable", reported as such). G2a quantity D = r_x - 0.5 c; passes iff D <= 0 and its 95% upper limit < 0. G2b is the same quantities inside each stratum, passing iff, in both strata, the lower 95% limit of r_x is above 0 and the upper limit of r_x / c is below 0.9 (ratio of the averages). Interval: leave-one-seed-block-out jackknife with t (7 degrees of freedom), computed from the leave-one-out statistics, which use all ordered 3-versus-3 disjoint splits of the 7 remaining blocks (35 x 4 = 140; the jackknife standard error is then slightly conservative because the sides are one block smaller); the interval is point estimate +/- t(0.975, 7) x jackknife SE.
- G3: A_{g,i} = mean correctness of item i in group g over all 40 models (balanced); sums of squares of the standard decomposition over (group g in 5 groups, stratum s, item i within stratum): SS_s, SS_g, SS_gs, SS_i(s), SS_gi(s). G3a: passes iff SS_gs >= 2 SS_s and the lower 95% jackknife limit of SS_gs - 2 SS_s is above 0. G3b: ratio SS_gi(s) / SS_i(s) with jackknife interval over seed blocks (A recomputed leaving one block out), prediction < 0.25 (passes iff the upper 95% limit < 0.25). A noise-floor correction (subtracting the expected sampling variance from the seed-block replicate variance) is reported as descriptive only.
- G4: as in 4.5. Fit sets are the 20 models of 4 seed IDs of one group; the test side is the other 4 seed IDs (20 models); "same group" and "other group" difficulties are fitted on the same 4 seed IDs. Per test seed block b the gap g_b is the mean of (CE_other - CE_same) over the splits where b is on the test side and the models of b; G4a uses the 8 values g_b: point estimate = mean, interval = t with 7 degrees of freedom (the leave-one-block-out jackknife of a mean), plus the exact paired sign-flip p-value over 256 flips (two-sided). G4a passes iff mean >= 0.05 nats and the lower limit of the interval > 0. G4b: ratio of means (CE_other - CE_stratum) / (CE_other - CE_same) with interval from the leave-one-block-out jackknife of the ratio; passes iff point >= 0.75 and G4a passed (if G4a fails the ratio is reported but G4b is "not testable").
- G5: on the balanced group, the same 70 splits, fit on 20 models, test 4 blocks; d_b = per-block mean of (CE_1PL - CE_stratum-1PL); passes iff the upper 95% t-limit of the mean of d_b is below 0.01; the 2PL pair is secondary.
- H1: for each fitted Rasch model, every pair of interior items (at least one right and one wrong answer) must have b ordered opposite to score; items answered by everyone or no one are reported as ties.
- DIF (E1 and E2): Mantel-Haenszel (continuity-corrected chi-square, 1 df) and logistic-regression DIF (likelihood-ratio test of group and group x score, 2 df), each matched on the total score of the other items of the pooled two-group sample cut into 5 equal-count bins; purification: items with p < 0.01 in a first pass are removed from the matching score and the test is repeated once; reported: proportion of items flagged at p < 0.05 and, separately, the number flagged after Holm correction at 0.05. Andersen-type test: a likelihood-ratio test of equal item difficulties in the two groups under the marginal Rasch likelihood (separate b and separate ability sd per group versus common b with a separate ability sd per group), with the p-value from the seed-block permutation of group labels within paired seed IDs (all 256 flips). This is a marginal-likelihood version, NOT Andersen's conditional likelihood: the conditional version needs elementary symmetric functions of 1,872 to 2,880 items, whose range exceeds double precision; the plan's wording is therefore changed here, before any data were opened, and the results say so.
- Stratum-subscore matching is used only as a residual check inside strata, as in 4.5.

### D. Simulation (E2) details
- Data generation exactly as 4.5: two item types of 500 items; logit = a_j (theta_m - c_j) + gamma x_(m,type) + sqrt(rho) delta_(b(m), j); theta ~ N(0,1) in both groups (impact cells: group means 0 and 0.5 or 1.5, sds 1 and 1.5); z_m ~ N(mu_g, sigma_E^2) with group means mu = +1 and -1 unless a cell says otherwise; delta ~ N(0,1) shared by the models of the same seed block in both groups (rho = 0 in the main grid; 0.4 and 0.8 in cell c); c_j ~ N(0, sd^2) independent of type.
- Blocks: the n models of a group are divided into 8 seed blocks as evenly as possible.
- To bound cost, E2 uses a thinned cross-fit: 8 fixed ordered splits (the same 8 in every replicate; chosen by the stream [20261211, 2, 0] before any result) and 2 item-half draws instead of 70 and 5; G7 uses 999 permutations and 60 random 3-set draws instead of 20,000 and 200. E1 and E3 use the full settings. The calibration conclusions drawn from E2 are about these thinned versions and say so.
- Gate pass rates in a cell are reported with Monte Carlo standard errors; a test counts as calibrated in a no-effect cell (gamma = 0, no impact) if its pass rate is within 3 Monte Carlo standard errors of 0.05. A gate whose pass rate in no-effect cells exceeds 0.05 by more than 3 standard errors is reported as not calibrated, with the cells; it is not silently re-tuned: any fix is a dated amendment.
- Minimum detectable cross-group gap: the smallest gamma in the grid at which G4a passes in at least 80% of 200 replicates, per n, reported with the grid.
- Replicates: 1,000 in every no-effect cell (gamma = 0, no impact), 200 elsewhere, as in the plan. If the run is cut by time, completed cells are reported, unfinished cells are listed, and nothing is dropped silently.

### E. WILD (E3) details
- Matrices: the 27 per-task matrices exactly as `build_matrices` of Experiment 71 (`BASE = 20261130`, `CAP = 2000`, `MIN_ITEMS = 250`; the `pooled` matrix is not used). Items with any missing cell in a matrix are dropped for E3; the count is reported per matrix.
- Families: the table below, frozen from the 65 model names alone. Only developer families with at least 6 models enter T; that rule leaves two families, Qwen (17 models, subsampled to 6 in every draw) and Yi (6 models). With two families T is one pair; this is stated as a power limit and is not repaired by adding families after seeing results.
- T: for the two families, within-family agreement = mean of the two Spearman correlations of item accuracy computed from two disjoint random sets of 3 models inside each family; between-family agreement = mean Spearman between a random 3-set of one family and a random 3-set of the other (same draw); T = within - between, averaged over 200 draws. Null: family labels permuted among the 12 models used inside 3 ability terciles (overall accuracy) 20,000 times; p = (1 + #{T_null >= T}) / (20,001); Holm over the 27 matrices; G7 passes iff at least 9 of 27 matrices are significant at Holm 0.05 (a frozen descriptive threshold). "Merged variants" analysis: one model per lineage (alphabetically first name), same rules.
- The release-date split is not run unless a table of public model and benchmark release dates is added as a dated amendment before it is analysed; otherwise results.md says "not run".
- The Rasch-tree secondary check is not run (R software is not part of this CPU environment); results.md says so.

### F. Code, tests, formal checks
- `irt_core.py` (fits, tests), `gates.py` (G2 to G5, G7, H1), `sim.py` (E2), `e1_checkpoints.py`, `e3_wild.py`, `verify.py`, `tests/`, `lean/`. pytest: H1 order on simulated complete matrices; parameter recovery in a well-specified simulation; analytic gradient against finite differences for the Rasch and 2PL M-step objectives; byte-identical reruns. Lean 4: (1) shared exposure vector implies the Bernoulli log-likelihood depends on complexity and exposure only through c_j - gamma E_type / a_j; (2) for fixed ability and an interior item the Rasch expected score is strictly decreasing in b, which with the score equation orders b opposite to score. Statements are about the matrix likelihood; `#print axioms` output saved.
- Step 1 data check stops the run on any failure (file counts 600, 600, 800; items per file; per-stratum accuracy equals the committed `accuracy_summary.csv` or `cell_test_metrics.csv` to 1e-9; seed IDs paired across mixtures; twins).

### G. Family table (65 WILD models, written from the model names alone)
| model | developer family | lineage | family size | G7-eligible (family has at least 6 models) |
|---|---|---|---|---|
| 01-ai/Yi-1.5-34B-Chat | Yi (01.AI) | Yi (01.AI) :: Yi-1.5-34B | 6 | yes |
| 01-ai/Yi-1.5-6B-Chat | Yi (01.AI) | Yi (01.AI) :: Yi-1.5-6B | 6 | yes |
| 01-ai/Yi-1.5-9B-Chat | Yi (01.AI) | Yi (01.AI) :: Yi-1.5-9B | 6 | yes |
| 01-ai/Yi-34B-Chat | Yi (01.AI) | Yi (01.AI) :: Yi-34B | 6 | yes |
| 01-ai/Yi-6B-Chat | Yi (01.AI) | Yi (01.AI) :: Yi-6B | 6 | yes |
| 01-ai/Yi-Coder-9B-Chat | Yi (01.AI) | Yi (01.AI) :: Yi-Coder-9B | 6 | yes |
| CohereForAI/aya-expanse-32b | Cohere | Cohere :: aya-expanse-32b | 5 | no |
| CohereForAI/aya-expanse-8b | Cohere | Cohere :: aya-expanse-8b | 5 | no |
| CohereForAI/c4ai-command-r-plus-08-2024 | Cohere | Cohere :: c4ai-command-r-plus-08-2024 | 5 | no |
| CohereForAI/c4ai-command-r-v01 | Cohere | Cohere :: c4ai-command-r-v01 | 5 | no |
| CohereForAI/c4ai-command-r7b-12-2024 | Cohere | Cohere :: c4ai-command-r7b-12-2024 | 5 | no |
| Qwen/Qwen1.5-14B-Chat | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen1.5-14B | 17 | yes |
| Qwen/Qwen1.5-32B-Chat | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen1.5-32B | 17 | yes |
| Qwen/Qwen1.5-4B-Chat | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen1.5-4B | 17 | yes |
| Qwen/Qwen1.5-7B-Chat | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen1.5-7B | 17 | yes |
| Qwen/Qwen2-1.5B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2-1.5B | 17 | yes |
| Qwen/Qwen2-72B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2-72B | 17 | yes |
| Qwen/Qwen2-7B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2-7B | 17 | yes |
| Qwen/Qwen2-Math-72B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2-72B | 17 | yes |
| Qwen/Qwen2-Math-7B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2-7B | 17 | yes |
| Qwen/Qwen2.5-0.5B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2.5-0.5B | 17 | yes |
| Qwen/Qwen2.5-1.5B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2.5-1.5B | 17 | yes |
| Qwen/Qwen2.5-32B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2.5-32B | 17 | yes |
| Qwen/Qwen2.5-3B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2.5-3B | 17 | yes |
| Qwen/Qwen2.5-72B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2.5-72B | 17 | yes |
| Qwen/Qwen2.5-7B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2.5-7B | 17 | yes |
| Qwen/Qwen2.5-Coder-14B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2.5-Coder-14B | 17 | yes |
| Qwen/Qwen2.5-Coder-32B-Instruct | Qwen (Alibaba) | Qwen (Alibaba) :: Qwen2.5-32B | 17 | yes |
| allenai/OLMo-2-0325-32B-Instruct | AI2 OLMo | AI2 OLMo :: OLMo-2-0325-32B | 4 | no |
| allenai/OLMo-2-1124-13B-Instruct | AI2 OLMo | AI2 OLMo :: OLMo-2-1124-13B | 4 | no |
| allenai/OLMo-2-1124-7B-Instruct | AI2 OLMo | AI2 OLMo :: OLMo-2-1124-7B | 4 | no |
| allenai/OLMo-7B-Instruct-hf | AI2 OLMo | AI2 OLMo :: OLMo-7B | 4 | no |
| claude-3-haiku | Anthropic Claude | Anthropic Claude :: claude-3-haiku | 4 | no |
| claude-3-sonnet | Anthropic Claude | Anthropic Claude :: claude-3-sonnet | 4 | no |
| claude-3.5-haiku | Anthropic Claude | Anthropic Claude :: claude-3.5-haiku | 4 | no |
| claude-3.5-sonnet | Anthropic Claude | Anthropic Claude :: claude-3.5-sonnet | 4 | no |
| deepseek-ai/deepseek-llm-7b-chat | DeepSeek | DeepSeek :: deepseek-llm-7b | 1 | no |
| gpt-4.1 | OpenAI GPT | OpenAI GPT :: gpt-4.1 | 5 | no |
| gpt-4.1-mini | OpenAI GPT | OpenAI GPT :: gpt-4.1-mini | 5 | no |
| gpt-4.1-nano | OpenAI GPT | OpenAI GPT :: gpt-4.1-nano | 5 | no |
| gpt-4o | OpenAI GPT | OpenAI GPT :: gpt-4o | 5 | no |
| gpt-4o-mini | OpenAI GPT | OpenAI GPT :: gpt-4o-mini | 5 | no |
| ibm-granite/granite-3.2-2b-instruct | IBM Granite | IBM Granite :: granite-3.2-2b | 2 | no |
| ibm-granite/granite-3.2-8b-instruct | IBM Granite | IBM Granite :: granite-3.2-8b | 2 | no |
| llama-3.1-70b | Meta Llama | Meta Llama :: llama-3.1-70b | 4 | no |
| llama-3.1-8b | Meta Llama | Meta Llama :: llama-3.1-8b | 4 | no |
| llama-3.2-1b | Meta Llama | Meta Llama :: llama-3.2-1b | 4 | no |
| llama-3.2-3b | Meta Llama | Meta Llama :: llama-3.2-3b | 4 | no |
| microsoft/phi-4 | Microsoft Phi | Microsoft Phi :: phi-4 | 1 | no |
| mistralai/Codestral-22B-v0.1 | Mistral AI | Mistral AI :: Codestral-22B-v0.1 | 5 | no |
| mistralai/Ministral-8B-Instruct-2410 | Mistral AI | Mistral AI :: Ministral-8B-2410 | 5 | no |
| mistralai/Mistral-7B-Instruct-v0.3 | Mistral AI | Mistral AI :: Mistral-7B-v0.3 | 5 | no |
| mistralai/Mistral-Small-Instruct-2409 | Mistral AI | Mistral AI :: Mistral-Small-2409 | 5 | no |
| mistralai/Mixtral-8x7B-Instruct-v0.1 | Mistral AI | Mistral AI :: Mixtral-8x7B-v0.1 | 5 | no |
| nova-lite | Amazon Nova | Amazon Nova :: nova-lite | 2 | no |
| nova-pro | Amazon Nova | Amazon Nova :: nova-pro | 2 | no |
| nvidia/Nemotron-Mini-4B-Instruct | NVIDIA | NVIDIA :: Nemotron-Mini-4B | 1 | no |
| swiss-ai/Apertus-70B-Instruct-2509 | Swiss AI Apertus | Swiss AI Apertus :: Apertus-70B-2509 | 2 | no |
| swiss-ai/Apertus-8B-Instruct-2509 | Swiss AI Apertus | Swiss AI Apertus :: Apertus-8B-2509 | 2 | no |
| tiiuae/Falcon3-10B-Instruct | TII Falcon | TII Falcon :: Falcon3-10B | 2 | no |
| tiiuae/Falcon3-7B-Instruct | TII Falcon | TII Falcon :: Falcon3-7B | 2 | no |
| utter-project/EuroLLM-22B-Instruct-2512 | EuroLLM | EuroLLM :: EuroLLM-22B-2512 | 2 | no |
| utter-project/EuroLLM-9B-Instruct | EuroLLM | EuroLLM :: EuroLLM-9B | 2 | no |
| zai-org/GLM-4-32B-0414 | Zhipu GLM | Zhipu GLM :: GLM-4-32B-0414 | 2 | no |
| zai-org/GLM-4-9B-0414 | Zhipu GLM | Zhipu GLM :: GLM-4-9B-0414 | 2 | no |


---

# The plan, verbatim
Copied from section 4 of the dated Google Doc "Difficulty, IRT and low accuracy is hard" (https://docs.google.com/document/d/1yKE2cuvRE-rSq2EFP7joc-UY8vpgzao6sXuPP-Ukt8g/edit), plan v2 of 11 Dec 2026. Tables are converted to Markdown pipes; no word is changed.

4. Experiment plan (the IRT invariance experiment in the-difficulty-confound): does item difficulty survive a change in training history?
Status: plan v2, written 7 Dec 2026 and revised 11 Dec 2026 after the QA in section 6 (Gemini 4 Carbon high through agy). Nothing here has been run. The run is a separate task, CPU only first. [Updated 11 Dec 2026: the run (experiment 31) and its Astra ultra QA are done; see results.md.] Folder number: Experiment 29 is already used on the repository (cosine decay versus constant alpha), so the run takes the next free number on main (31 expected, 30 is planned for another track) and says which.
4.1 Question and terms (one meaning each, used the same way everywhere)
Question. Is a low item accuracy a property of the item, or of the item together with the training history of the models that answered it?
Item accuracy: share of models in a group that answer an item correctly.
IRT difficulty (b): the difficulty parameter of a Rasch (1PL) fit to one group's model-by-item correctness matrix; higher b means harder, so b runs opposite to item accuracy. A 2PL fit is the secondary check.
Intrinsic complexity: a property of an item fixed by construction (carry-chain length in addition). Never fitted.
Exposure: the share of training mass on an item's type, set by design (the mixture q in Experiments 03 to 08). In D1 all mixtures start from one common balanced warm-up (500 updates), so exposure differs only after it.
Training-history group: models trained under one exposure schedule.
Impact: a difference in the ability distribution of two groups (not a property of items).
Differential item functioning (DIF): an item's difficulty differs between groups at equal ability. This is what the question asks about.
Invariance: no DIF. Under a Rasch fit it also implies the same item-accuracy order in every group up to noise; under a 2PL fit it does not (curves cross), so ranks and parameters are tested separately.
4.2 Hypotheses, predictions and gates (frozen in PROTOCOL.md before any item-level analysis)
What is prospective. I read the per-mixture, per-stratum accuracies in the repository (the aggregate files) before writing these predictions, and I ran no item-level analysis. So G2a and G3 are aggregate-informed confirmations and the results label them so; G2b, G3b, G4, G5 and G7 depend on item-level data nobody has opened and are fully prospective. A gate miss is reported with the same prominence as a pass.

| ID | Hypothesis (plain words) | Prediction | Gate (decision rule) | Data |
|---|---|---|---|---|
| H1 | Check, not a finding: in a Rasch fit to a complete matrix, difficulty order is the reverse of item accuracy order | Exact for items with at least one right and one wrong answer | Unit test (pytest, and a Lean 4 lemma): sign of (b_j minus b_k) is the opposite of the sign of (score_j minus score_k) for every pair of interior items, in every group; items answered by nobody or everybody are reported as ties, never ordered | D1, D2, D3, WILD |
| H2 | Models from different training histories rank the same items in very different orders, beyond noise | Pooled cross-group Spearman of item accuracy between about -0.7 and -0.3 for the two extreme exposure mixtures; within-stratum cross-group correlation positive but below the ceiling | G2a (pooled): r_x is at most 0.5 times c, with the upper 95% limit also below 0.5 times c. r_x is the cross-group Spearman between group 1 on seed blocks S and group 2 on the other 4 blocks, averaged over all 70 ordered 4-versus-4 splits. c = sqrt(r_w1 times r_w2), where r_wg is the same 4-versus-4 Spearman inside group g (so both sides have 20 models and no Spearman-Brown step is needed). G2b (within stratum): same r_x and c computed inside each stratum; pass if the lower 95% limit of r_x is above 0 and the upper limit of r_x over c is below 0.9. Primary D1, replication D2 | D1, D2 |
| H3 | The reversal is an exposure-by-type interaction, not an item main effect | Interaction dominates the stratum effect; item-specific departures inside a stratum are small | G3a: in the full decomposition of item accuracy (group, stratum, item within stratum, group by stratum, group by item within stratum; seed-block cell means over all five mixtures) the group-by-stratum sum of squares is at least 2 times the stratum sum of squares. G3b (reported with a seed-block interval): group-by-item-within-stratum divided by item-within-stratum sum of squares; prediction under 0.25 | D1, D2 |
| H4 | One latent dimension cannot carry the transfer of difficulty across histories; one ability per item type can | Difficulty transferred from the other group predicts worse than own-group difficulty; a stratum-specific ability closes most of the gap | G4a: held-out cross-entropy per cell with difficulty from the other group minus with difficulty from the same group, both fitted on 4 seed blocks (20 models) and the other group's blocks disjoint in seed ID from the test blocks, is at least 0.05 nats with the 95% interval above 0. Primary contrast: mixtures .1 and .9, both directions; all ordered pairs secondary. G4b: the stratum-specific ability model (other group's difficulty centered to mean 0 inside each stratum) removes at least 75% of that gap: CE_other minus CE_stratum is at least 0.75 times (CE_other minus CE_same). If G4b passes, the non-invariance is a shift per item type; if it fails with G4a passing, it is item-level DIF | D1, D2 |
| H5 | Control: with one history only (balanced mixture), the stratum-specific model adds nothing | The extra ability per type buys under 0.01 nats per cell | G5: on the balanced group alone, the upper 95% limit of (CE_1PL minus CE_stratum-1PL) is below 0.01 nats; the same for 2PL versus stratum-2PL as secondary. Negative differences (overfitting) are reported as such | D1, D2 |
| H6 | In a population where all models share one exposure profile, intrinsic complexity and exposure cannot be separated; varying exposure across models separates them | Fitted b recovers complexity plus an exposure shift, not complexity | G6a: algebraic identity checked in Lean 4 (for the Bernoulli log-likelihood of a model-by-item matrix) plus a seeded pytest. G6b: simulation grid (below): within-cell rank correlation of fitted b with complexity falls by at least 0.2 against the no-exposure cell when exposure differs across item types and all models share it, and returns to within 0.05 of the no-exposure cell when exposure varies across models (spread 1) and n is at least 80; asymmetric group means included | Simulation |
| H7 | Real LLMs: models from different developer families rank the same items differently, more than chance | Not expected in most matrices: deployed models share much training data. My prior: about 30% that G7 passes | G7: T (defined in 4.5) is above the 95th percentile of a permutation null (family labels permuted among models inside 3 ability strata, 20,000 draws) with Holm correction over the 27 matrices; G7 passes if at least 9 of 27 matrices are significant (a frozen descriptive threshold of one third, not a test); results shown also with same-checkpoint variants collapsed | WILD, 65 LLMs by 27 benchmarks |
| H8 | Optional, stage 3, needs Brando's yes (GPU): same effect in real small language models | Item-level arm-by-item interaction above the seed-noise null | G8 in a stage-3 protocol, frozen only if stage 3 is approved. Strata are the two sources (GSM8K versus MATH-500) and the MATH-500 subject tags; the gate applies only if the base model scores at least 10% on MATH-500 and is otherwise reported as untestable; the E2 power for 6-versus-6 seed halves decides whether 12 seeds per arm are enough | Qwen2.5-0.5B, g1 harness |


4.3 Metrics and reporting order
Every table leads with the proper scores, then rank correlation. Differences are always stated as "A minus B" in words, with the sign meaning.

| Order | Metric | One-line definition | Better |
|---|---|---|---|
| 1 | Cross-entropy (CE), nats per cell | Mean negative log probability assigned to the observed correct or wrong outcome of a held-out model-by-item cell | Lower |
| 2 | Brier score (equals the ranked probability score for a binary outcome) | Mean squared difference between predicted probability and the 0/1 outcome | Lower |
| 3 | Total variation distance (TVD) | Mean over items of the absolute difference between the predicted and the empirical per-item success probability in the test group | Lower |
| 4 | Spearman correlation | Rank correlation of item difficulty or item accuracy between two groups (secondary, never the headline) | Higher means more invariant |
| 5 | Pearson correlation | Same, linear (secondary) | Higher means more invariant |


Uncertainty. The independent unit is one seed block (8 per mixture), never an item or a width. Primary interval: leave-one-seed-block-out jackknife with t (7 degrees of freedom), plus an exact paired sign-flip test over the 8 seed pairs (256 flips) for group contrasts. The 20,000-draw paired seed-block bootstrap stays as a secondary interval and is never applied to a statistic built from 4-versus-4 splits, because a resampled block can land on both sides of a split. Every table states data and split, n, the difference order, interval type, and model, harness and hardware.
4.4 Data (verified present in the repo on 7 Dec 2026)

| ID | Source | What it holds | Role |
|---|---|---|---|
| D1 | archive/03_answer_matched_alignment, results folder | 600 test files (8 seeds x 5 widths x 5 mixtures q = .1 .3 .5 .7 .9 x 3 checkpoints 300, 1000, 3000), each with item_id, prediction, bits; 1,872 fixed test items; the correct answer is a plus b from heldout_items.npz. The 40 warm starts (8 seeds x 5 widths) and the balanced warm-up pool are shared by all five mixtures: seed s is paired across mixtures | Primary |
| D2 | archive/06_compositional_carry_marginal_matched | 600 test files, mixtures .1 .2 .5 .8 .9, 2,880 items, per-column carry rates matched | Replication |
| D3 | archive/07_prequential_mdl_and_length_transfer | 800 test files with heterogeneous pretraining histories (checkpoints 0, 100, 300, 1000 of adaptation), 2,880 items | Secondary, descriptive only: the starting-model history is the grouping; the executor writes the exact two-group contrast into PROTOCOL.md from the data dictionary (no accuracy opened) and runs G2 and G4 on that one contrast |
| D4 | judges-dont-need-psychometrics-or-corr, experiment 71 | WILD (kensho/WILD, SHA-256 a05b8203...), 65 LLMs by 27 benchmarks; loader and IRT fitter already in scripts/ of experiment 71. The experiment 71 fitter ran on these matrices before, so family rules are frozen from model names alone before any new analysis | H7 |


Primary checkpoint: the last one (3000 in D1 and D2, 1000 in D3). Earlier checkpoints are secondary. The 40 models in a mixture are 8 independent seed blocks times 5 widths; widths within a seed share a warm start, so uncertainty is by seed block. Because seed s shares its warm start across mixtures, any cross-group comparison uses disjoint seed IDs on the two sides (see G2 and G4); the first data check also records whether item pairs a plus b and b plus a both occur, and halves of items keep such twins together.
4.5 Design
Estimation (all fits). Marginal maximum likelihood (ability integrated out, 41-point quadrature) with an N(0, 2^2) prior on every item difficulty b, a N(0, 0.5^2) prior on log discrimination in 2PL, and the scale fixed by centering b to mean 0 (inside each stratum in the stratum-specific model, where ability is one per item type). No clipping of probabilities: the prior keeps b finite, so unanimous items need no special rule. Joint maximum likelihood is not used for tests because it is biased at 20 to 40 models.
E1, existing checkpoints (CPU, minutes). For each dataset and mixture build the 40-model by item correctness matrix. Run the H1 test, then G2 to G5. Cross-fit protocol for G4: for each of the 70 ordered 4-versus-4 splits of the 8 seed IDs, the test models are the 4 blocks of one side; difficulty "from the same group" is fitted on the other 4 seed IDs of the same mixture; difficulty "from the other group" is fitted on the same other 4 seed IDs of the other mixture (so both fits have 20 models, and none shares a seed ID, hence none shares a warm start, with the test models). Each test model's ability, and in the stratum-specific model each of its per-type abilities, is estimated from a random half A of the items (stratified by type), and the cells scored are its half B; the halving is done in both directions (A to B, B to A) and 5 random draws. Invariance tests: Mantel-Haenszel and logistic-regression DIF matched on the purified total score (items flagged as DIF are removed from the matching score and the test is repeated), and Andersen's conditional likelihood ratio test of equal difficulty between two groups, with p-values calibrated by seed-block permutation. Stratum-subscore matching is used only as a residual check inside strata, never as the DIF test, because it removes the stratum-wide shift by construction.
E2, simulation (CPU, about 6 to 12 CPU-hours, estimate). Two item types, 500 items each; logit = a_j (theta_m - c_j) + gamma x_(m,type), with x = +z_m on type A and -z_m on type B. Main grid: gamma in {0, 0.5, 1, 2}; spread of z, sigma_E in {0, 0.5, 1}; models per group in {20, 40, 80, 160}; a_j equal to 1 or lognormal(0, 0.4); sd of c_j in {0.5, 1.5}. Added cells from the QA: (a) group means of z equal to +1 and -1, plus asymmetric means (+0.3 and +1.0) and one population where all models share z = +1 with sigma_E = 0; (b) impact cells with gamma = 0, group ability means differing by 0.5 and 1.5 and unequal ability spreads, with a_j varying, to see whether crossing curves cause false alarms in G2, G4, G7 and the DIF tests; (c) clustered responses: 8 seed blocks x 5 widths with within-seed correlation 0, 0.4, 0.8, and 5 to 8 groups of 6, 8 and 15 models for G7; (d) item-level DIF on top of the stratum effect (gamma_j = gamma_type + eta_j, sd of eta 0.5) to check that G4b fails when non-invariance sits below the stratum; (e) four unbalanced strata (400, 300, 200, 100 items). Replicates: 1,000 in every no-effect cell, 200 elsewhere. A test counts as calibrated in a no-effect cell if its rejection rate is within 3 Monte Carlo standard errors of 0.05. Outputs: Spearman of fitted b with complexity and with accuracy; type I error and power for each gate in E1 and E3 (G2, G3, G4, G5, G7 and the three DIF tests), not only for the two tests; cross-group CE gap. Sets the minimum detectable effect for E1 and E3 before they run.
E3, WILD (CPU, 1 to 3 CPU-hours). Reuse experiment 71's loader and fitter. Groups are developer families (at least 6 models each). The family-assignment table is frozen from the 65 model names alone: one row per model with developer family, same-checkpoint variants (base, instruct, quantized) merged into one lineage, and parameter-size ladders flagged. Statistic T for a matrix: for every pair of families, the mean of the two within-family agreements minus the between-family agreement, where each agreement is a Spearman correlation of item accuracy computed from random disjoint 3-model sets (families with more than 6 models are subsampled to 6; 200 random draws), averaged over all pairs. Ability strata for the null are terciles of overall accuracy. A Rasch-tree DIF analysis on family, size, release date and base-versus-instruct is run as a secondary check where the software allows it. Secondary split: models released before versus after the benchmark's public release date, only where both dates are public.
E4, stage 3, needs a yes. Qwen2.5-0.5B with the g1 harness, 2 arms (grade-school-style versus olympiad-style training text) x 12 seeds, 40M tokens each, about 0.3 to 0.6 GPU-hours per run on an H100 (from the 43,000 tokens per second measured in the g1 pilot), so about 7 to 15 GPU-hours on the free Sherlock public partition. Read out on GSM8K and MATH-500 items with the gates in H8. Not started unless E1 to E3 say it is worth it.
4.6 How to read the outcomes (decided in advance)

| Outcome | What it would mean |
|---|---|
| G2a, G3a, G4a pass, G4b and G5 pass | Difficulty is not an item property under changed training history in this synthetic setting; one-dimensional IRT difficulty is the wrong summary, and a stratum-specific ability (a multidimensional IRT model) is enough to represent it |
| G2a fails (cross-group agreement stays near the ceiling) | The pet peeve has no support in addition checkpoints; report as a negative |
| G2a passes, G4b fails | Non-invariance goes beyond item-type structure (item-level DIF); look at finer item features |
| G2a passes but E2 shows crossing-curve false alarms of the same size | The rank change may be impact plus unequal discrimination, not exposure; lean on G4 and the DIF tests |
| G7 passes | Deployed LLMs also disagree about which items are hard, by developer family |
| G7 fails with G2 passing | Item accuracy is stable across today's models (shared training data) but not under controlled exposure change; the claim concerns interventions and future models |


Scope limits written into the protocol: synthetic 3-digit addition and WILD only; results do not show that most difficulty across language-model benchmarks is exposure. Claims limited to the models and items tested (the repo's own rule).
4.7 Cost, harness and timing
Spend: no paid API call in E1 to E3 (CPU only). E4 would use free GPU hours on Sherlock (queue wait applies) and any paid run waits on Brando's spend yes.
Agent work: one in-depth item. The executor builds and runs the code; a second agent, in a separate run that sees only PROTOCOL.md and the saved matrices (not the executor's code), writes the independent recompute; then a result QA.
Harness and models (proposed): executor Claude Code (Vals Claude, Opus 5.5) or Codex (Astra 6.2); independent recompute by the other; plan QA done on 11 Dec 2026 by Gemini 4 Carbon high through agy CLI 1.5.17; result QA by Vals Codex Astra 6.2 ultra plus Claude Vals max. Each result will name its model and harness.
Timing: E2 first (calibrates), then E1, then E3. First numbers the same day for E1.


---

# Dated amendments
### Amendment 1 (11 Dec 2026, written before any E1, E2-result or E3 analysis; applies to E1, E2 and E3)
- Data check (the only item-level step so far, run after the freeze commit and before any gate): for all three datasets every file has the item order of `heldout_items.npz`; correctness (prediction equals a + b) reproduces the repository's `test_metrics.csv` stratum counts exactly (D1, D2; D3 for steps 100, 300 and 1000), the cell counts of `cell_test_metrics.csv` exactly (D2, D3, all steps including step 0), the mean bits of the test metrics, and the `accuracy_summary.csv` accuracies of D1 to 1e-16. D3 has no stratum-level repository metrics at step 0 (cell counts are checked instead). No twin item pairs, a <= b everywhere, S_iso equals carry == 1 in D2 and D3. Stratum sizes: D1 936/936 (carry 0/2), D2 and D3 1,440/1,440 (carry 1/2).
- Seed IDs are the eight per-dataset IDs 2101, 2202, ..., 2808 (D1), 6101, ..., 6808 (D2), 7101, ..., 7808 (D3); block k = k-th ID in this order; rows of a matrix are seed-major, widths in increasing order.
- E2 scale. The plan's 6 to 12 CPU-hour estimate is about 15 times too low for the full grid (a replicate costs about 7 s on the shared node). E2 therefore runs in 25-replicate chunks in a fixed priority order: no-effect calibration cells (gamma 0, sigma_E 0.5, sd c 1.5; 1,000 replicates), reference power cells and all QA cells (a) to (e), the Andersen-type test cells, the G7 family cells, then the rest of the main grid. The run stops at a wall-clock cap; cells that did not reach their replicate target are listed with their achieved replicate counts, and no cell is dropped silently. E2 results that are in before E1 and E3 start are used for the minimum detectable gap.
- The Andersen-type permutation test is run in two E2 cells only (n = 40, gamma 0 and 1) because one replicate costs about 100 s.
- G7 in E2: k families of the stated sizes (6, 8, 15 or mixed), items 1,000 (two types as elsewhere), ability N(0,1), family-specific item shifts delta_fj ~ N(0, rho) with rho 0 (null), 0.4, 0.8; 999 label permutations inside ability terciles; T and the null use the same statistic as E3 below, computed with 60 random 3-set draws per T.
- E3 reading of T (frozen before E3 runs). (i) The plan's 27 matrices are the 26 per-task matrices that `build_matrices` returns (pooled excluded); Holm is over 26 and the descriptive G7 threshold is 9 of 26 (one third rounded up). (ii) T uses the exact average over all 3-versus-3 splits inside a 6-model subset of each family instead of 200 random 3-set draws (the limit of those draws); the observed T averages this over 200 random 6-subsets of the 17-model Qwen family (Yi has exactly 6). (iii) The null permutes family labels inside ability terciles of one random 6 + 6 model subset pair per permutation (a fresh Qwen subset each time, so the null includes subset variability and is conservative against the observed average), 20,000 permutations. (iv) The merged-lineage variant keeps one model per lineage (alphabetically first name): Yi keeps 6 models (6 lineages) and Qwen 14 (14 lineages), so both stay eligible and the same rules apply.

### Amendment 2 (11 Dec 2026, after the E2 no-effect and reference cells were in, before any E1 gate or E3 statistic was computed)
- E2 reference cells (gamma 0.5, 1, 2; n 20 to 160; 200 replicates; no-effect cells at 475 of 1,000 replicates at this point) were read before E1 started. They are used only for the minimum detectable gap. No gate, threshold, metric or contrast was changed after reading them.
- Gate directions as implemented (clarifying section C, no change of rule): G2a, G2b, G3a, G4a and G4b pass when they find non-invariance (G2b: within-stratum cross-group agreement below 0.9 of its noise ceiling); G3b and G5 pass when they find the invariant picture (G3b: group-by-item variance within strata small; G5: stratum-specific abilities not better than one ability).

### Amendment 3 (11 Dec 2026, written after E1 and E3 were analysed; changes no gate, threshold or contrast)
- E2 was stopped on 11 Dec 2026 at 25,025 of 86,000 planned replicates, in the priority order stated in Amendment 1: all no-effect and reference cells, all QA, Andersen-type and G7 cells (19,600 replicates), then 5,425 replicates of the gamma > 0 main grid (25 or 50 of 200 per cell); the gamma 0 main grid was not run. Rates from partially run cells are not used for conclusions.
- E1 and E3 ran with the full settings (70 ordered splits, 5 item-half draws; 200 random 3-sets and 20,000 permutations). The independent recompute (Step 6) was done by a second agent in a separate run from this file and the saved matrices only, for G2a, G2b, G3a, G3b and G4a of the three primary settings.
- G6b (simulation of the rank correlation of fitted difficulty with complexity) was not evaluated, H8 (GPU) was not run, and the release-date split and the Rasch-tree check were not run.

### Amendment 4 (11 Dec 2026, after the Codex GPT-6 Astra ultra QA of commit 72a4b7c6; changes no gate, threshold or contrast, and the text above stays as frozen)
These record where the committed code differs from the frozen text above, so the results are read as what was implemented.
- TVD in E1 is computed inside each five-model seed block and then averaged; the written definition (section 4.3) is over the full 20-model test split. Both are in results.md. CE, Brier and all gate decisions are unaffected.
- E3: observed T averages exact 3-versus-3 statistics over 200 random six-model Qwen subsets; the null fixes one six-Qwen plus six-Yi subset for all 20,000 permutations (Amendment 1 said a fresh subset each time). The effect on 2 of 26 is not replayed here.
- DIF (E1, E2): MH uses five quantile bins of the pooled score, LR uses the continuous standardized pooled score, both with MH-only purification and with a retained item contributing to its own matching score; the frozen text said leave-item-out, binned. E2 calibration applies to the implemented versions.
- Ordinary 1PL cross-fit predictions use the uncentered b with the zero-mean ability prior; centered b is used for reported difficulty comparisons and stratum-specific predictions are within-stratum centered. The independent recompute used centered b for ordinary predictions.
- E2's G5 column evaluates the first simulated group (exposure mean about +1), not the balanced-history control (H5) that E1 uses.
- G6a: a stored Lean axioms receipt exists; the seeded pytest required by section G6 is not included and the Lean/Mathlib environment is not pinned. G6b was not evaluated.
- G7 failure does not establish that item accuracy is stable across deployed models; with only Qwen and Yi eligible it is inconclusive. The row "G7 fails with G2 passing" in the interpretation table above is read that way.
- Timing: the original protocol was committed 08:43:56 PST (6b64c1c5) and its hash recorded at 08:44:12 (4fc84155); Amendments 1 to 4 were committed with the results, and their stated earlier preparation times are self-reported.
