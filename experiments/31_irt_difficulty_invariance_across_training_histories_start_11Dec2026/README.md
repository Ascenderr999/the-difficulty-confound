# Experiment 31: does item difficulty survive a change in training history? (IRT invariance)

**Doc link:** <https://github.com/brando90/the-difficulty-confound/blob/main/experiments/31_irt_difficulty_invariance_across_training_histories_start_11Dec2026/README.md>

**TLDR:** IN PROGRESS (started 11 Dec 2026). CPU-only test of Brando's pet peeve: is low item accuracy a property of the item, or of the item together with the training history of the models that answered it? Plan v2 (QA'd by Gemini 4 Carbon high on 11 Dec 2026) is copied verbatim into [PROTOCOL.md](PROTOCOL.md), frozen and committed before any `test_*.npz` or Experiment 71 result file was opened. Bottom line: (placeholder, filled after the run).

- PROTOCOL.md commit (frozen before item-level analysis): `6b64c1c5e0ab3df1e23a74796a31f0c880ef7f1c` (pushed to main 11 Dec 2026)
- Design: E2 simulation first (calibration and minimum detectable effect), then E1 on archive 03, 06, 07 checkpoints, then E3 on WILD. E4 (GPU) is not part of this experiment.
- Terms (one meaning each): item accuracy; IRT difficulty (b); intrinsic complexity; exposure; training-history group; impact; differential item functioning (DIF); invariance. Definitions are in PROTOCOL.md section 4.1.
- Run by ub9sc (Brando's assistant) on skampere1 CPUs. No paid API, no GPU.
