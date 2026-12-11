# Experiment 31: does item difficulty survive a change in training history? (IRT invariance)

**Doc link:** <https://github.com/brando90/the-difficulty-confound/blob/main/experiments/31_irt_difficulty_invariance_across_training_histories_start_11Dec2026/README.md>

**TLDR:** DONE for E1 and E3, E2 partial (11 Dec 2026). CPU-only test of whether low item accuracy is a property of the item or of the item together with the training history of the models that answered it. In D1 and D2 (arithmetic checkpoints, mixtures 0.10 versus 0.90, step 3000) a difficulty fitted on the other mixture predicts held-out answers worse than one fitted on the same mixture by 0.467 nats (95% interval 0.432 to 0.502) and 0.300 (0.265 to 0.335) of cross-entropy (threshold 0.05); cross-mixture Spearman of item accuracy is -0.72 and -0.34 against within-mixture ceilings 0.92 and 0.83. Most of the gap (95% and 88%) is a shift per item type, but G3b missed its prediction (item-level departures inside a stratum are not small). D3 (pretraining histories, secondary) fades to a gap of 0.010 by step 1000. On 65 real LLMs (26 benchmark matrices) G7 fails: 2 of 26 Holm-significant, only two eligible families. Details, tables and limits: [results.md](results.md).

- Protocol: [PROTOCOL.md](PROTOCOL.md), frozen and committed (`6b64c1c5e0ab3df1e23a74796a31f0c880ef7f1c`) before any item-level analysis; dated amendments at its end.
- Results: [results.md](results.md) (bottom line first; CE, Brier, TVD first, then Spearman and Pearson; intervals are leave-one-seed-block-out jackknife, 8 seed blocks), [figures/](figures/) (grid on), [results/](results/), [data/matrices/](data/matrices/) (saved response matrices), [ARTIFACT_SHA256.json](ARTIFACT_SHA256.json).
- Checks: [code/verify.py](code/verify.py) recomputes the primary G2 and G3 from the saved matrices to 1e-9; pytest (6 tests) in [code/tests/](code/tests/); Lean 4 lemmas in [lean/](lean/) (no sorry); independent recompute by a second agent from PROTOCOL.md and the matrices only in [independent_recompute/](independent_recompute/): same verdicts.
- Design: E2 simulation (calibration and minimum detectable effect; 25,025 of 86,000 planned replicates, the rest listed in results.md), E1 on archive 03, 06, 07 checkpoints, E3 on WILD. E4 (GPU) was not run.
- Terms (one meaning each): item accuracy; IRT difficulty (b); intrinsic complexity; exposure; training-history group; impact; differential item functioning (DIF); invariance. Definitions are in PROTOCOL.md section 4.1.
- Run by ub9sc (Brando's assistant) on skampere1 CPUs. No paid API, no GPU.

[Archive index](../archive/README.md) · [Second-look audit (Issue #8)](../archive/SECOND_LOOK_AUDIT_ISSUE_08.md) · [Collaborator onboarding & next directions](../ideas/COLLABORATION_ONBOARDING.md) · [Repo rules](../../AGENTS.md).

QA: independent Codex GPT-6 Astra ultra review of commit 72a4b7c6, [QA_astra_ultra_11Dec2026.md](QA_astra_ultra_11Dec2026.md); changes are listed at the end of [results.md](results.md) and in Protocol Amendment 4.
