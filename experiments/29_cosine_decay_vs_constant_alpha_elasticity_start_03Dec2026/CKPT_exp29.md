# CKPT: Experiment 29 (cosine decay vs constant LR, step-limited elasticity)

**As of:** 12-11-2026 (runs finished 12-03-2026; mid-QA by Gemini 4 Carbon medium effort, Antigravity CLI, 12-11-2026: `plan/QA_results_exp29.md`, PASS WITH FIXES, 5 doc/report fixes applied here).

- **Status:** COMPLETE. `state/ALL_DONE` present; 2/2 smoke, 32/32 disclosed pilot (`seed = 29919`, `hmm_n032_p1`) and 360/360 gated shards `DONE` and `VERIFIED` (float64 checkpoint replay, stream SHA-256 parity, exact applied first/last LR).
- **Freeze pins:** `state/PROTOCOL_SHA256` = `67e0717cefd8be79a0c76d2376a4404df9bad979e5485d5c91f2855298b1ec69`; `state/PREDICTIONS_SHA256` = `a548ecac90cc213eeca381243b82253f9eec67c17d3e2b9ffce96a91f0be6379` (both written before any gated run; unchanged).
- **Stage 0:** `pytest` 5/5 and `run29.py --check-only` (train/validation/test SHA-256 overlap 0). Two false starts are in `logs/autopilot29.log` lines 1-10 (08:33 start halted on a failed `pytest29`, 08:35 restart passed 08:47).
- **Pilot:** selected LR multipliers (validation split only): `S|16|constant 4, S|16|cosine 8, S|128|constant 4, S|128|cosine 4, M|16|constant 8, M|16|cosine 8, M|128|constant 4, M|128|cosine 4` (`runs/pilot/pilot_selection.json`).
- **Gated run:** `launch/autopilot29.sh` on `skampere1` GPUs 4-7, 8.1053 physical GPU-card-hours (cap 12.0), 32.0658 total `status.tsv` job-slot hours.
- **Verdicts:** G1 SUPPORTED, G2 SUPPORTED, G3 NOT_ESTABLISHED, G4 NOT_SUPPORTED, G5 SUPPORTED (see [results.md](results.md)); G3 and G4 are prediction misses.
- **Re-run the report (CPU):** `CUDA_VISIBLE_DEVICES= python3 expt_v1/report29.py`; verify with `python3 expt_v1/verify29.py`.
- **Next:** Experiment 30 (real-LLM g2/g3) is planned, not started.
