# Experiment 32: pooled verdict on the main hypothesis

**Doc link:** <https://github.com/brando90/the-difficulty-confound/blob/main/experiments/32_main_hypothesis_pooled_verdict_start_13Dec2026/README.md>

**TLDR:** Pools every frozen gate that bears on the core hypothesis (observed difficulty depends on training history, not only on the item), recomputes the four ranking-reversal gates from two different committed tables with code that shares nothing with the original analyses, and adds one exploratory check: does the reversal survive at the largest network width, where accuracy saturates? CPU only, no new GPU runs.

- Results and verdict: [results.md](results.md)
- Log, QA and decisions: [CKPT_exp32.md](CKPT_exp32.md)
- Code: `recompute32.py` (seed-width tables), `bits_reversal32.py` (per-seed test metrics, accuracy and bits), `verify32.py` (asserts against the frozen summaries)
- Reproduce: `python3 recompute32.py <repo> results && python3 bits_reversal32.py <repo> results && python3 verify32.py <repo> results` (numpy only; about 10 s)
- Receipts: [ARTIFACT_SHA256.json](ARTIFACT_SHA256.json)

**TLDR-end:** [the-difficulty-confound: Exp 32] Confirmed on controlled addition as a width-averaged effect (four 8-seed feedforward reversal gates, recomputed to 1e-9); exploratorily the 10-point bar fails at the largest width in 03, 04, 05 and 06; not established on real LLMs (frozen g1 tier unrun; E-H -0.94 at 10M and -1.29 at 40M seed 0); g1 seeds 1-2 and g2/g3 seed 0 still to run.
