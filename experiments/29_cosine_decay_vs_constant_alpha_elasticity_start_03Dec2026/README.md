# Experiment 29: Cosine Learning-Rate Decay vs Constant Schedule Test of Step-Limited Dilution Elasticity (`29_cosine_decay_vs_constant_alpha_elasticity_start_03Dec2026`)

**Doc link:** <https://github.com/brando90/the-difficulty-confound/blob/main/experiments/29_cosine_decay_vs_constant_alpha_elasticity_start_03Dec2026/README.md>

**As of:** 12-03-2026.

Tests whether [Experiment 26](../26_batch_size_critical_batch_elasticity_start_01Dec2026/results.md)'s step-limited dilution findings (`G1`–`G5` supported under a constant learning rate) survive a Chinchilla horizon-matched cosine learning-rate decay (`0.1x` floor at each target stopping budget $T_h \in \{2^{20}, 2^{22}, 2^{24}, 2^{26}\}$) across batch sizes $B \in \{16, 128\}$, target shares $\alpha \in \{0.05, 0.25, 1.00\}$, causal transformer scales `S` (`3.16M` non-embedding params) and `M` (`25.22M` non-embedding params), and `6` fresh stratified `(seed, target)` blocks (`29101..29606` across `hmm_n008_t1..t3` and `hmm_n032_t1..t3`).

- **Locked protocol:** [PROTOCOL.md](PROTOCOL.md)
- **Pre-run predictions (incl. censoring-rate calls):** [PREDICTIONS.md](PREDICTIONS.md)
- **Live checkpoint & launch command:** [CKPT_exp29.md](CKPT_exp29.md)
- **Live results status:** [results.md](results.md)
- **Code & deterministic tests:** [`expt_v1/`](expt_v1/) (imports Experiments 13, 24, and 25 read-only)
- **Idempotent autopilot launcher:** [`launch/autopilot29.sh`](launch/autopilot29.sh) (parent-shell reaping, separate physical GPU-card-hours vs job-slot hours, `12.0` GPU-card-hour hard cap, planned for `skampere1` GPUs `4, 5, 6, 7`)

**TLDR-end:** [the-difficulty-confound: Exp 29 README] Pre-registered horizon-matched cosine-decay vs constant-LR test of step-limited dilution elasticity across $B \in \{16, 128\}$, $\alpha \in \{0.05, 0.25, 1.00\}$, and `S`/`M` transformers on `skampere1` GPUs `4–7` (`12.0` GPU-card-hour hard cap, no raise).
