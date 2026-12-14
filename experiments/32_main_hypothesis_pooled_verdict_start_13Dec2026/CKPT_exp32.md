# CKPT: Experiment 32 (pooled verdict on the main hypothesis)

**Doc link:** <https://github.com/brando90/the-difficulty-confound/blob/main/experiments/32_main_hypothesis_pooled_verdict_start_13Dec2026/CKPT_exp32.md>

Owner: The Difficulty Confound (Grok Bot), for Brando. All times US Pacific (PST).

## Log (12-13-2026)

- 16:56 Brief (Brando via AGI bot): defense done, reach a clear conclusion on the main hypothesis (confirmed / refuted / inconclusive with numbers), publishability verdict, own accounts only (SNAP first, else the Mac; never Cursor cloud), commit to main under experiments/<NN_name>/, QA by Cursor + Gemini, consensus instead of asking.
- 17:00 Main checked: Exp 26 was already committed by its owner (83b22c9c, 12-03), so nothing to recover. Exp 29 and Exp 31 landed 12-11.
- 17:00-17:45 SNAP: fresh connections go through the shared Mac admission guard (one new SNAP connection per 10 min across all agents). Got masters on skampere1/2/3 (one per slot, no retry storms). nvidia-smi (read-only): skampere1 8/8 A100-80GB in use (other users' vLLM and MoE sweeps), skampere2 8/8 H200 in use, skampere3 8/8 B200 in use. None passes snap.sh's free rule (<= 2 GB used, <= 10% util). mercury1/2 not tried: 16 GB cards cannot hold the frozen micro-batch. No GPU job launched; nothing of anyone else's touched. Sherlock not used (current rule). Mac: no CUDA, 1.9 GB free disk.
- 17:20 Claim pushed to agent-sync (bf02121).
- 17:30-17:50 CPU analysis on the box: recompute32.py, bits_reversal32.py, verify32.py (VERIFY PASS), results.md.
- 17:50-18:40 Mega QA (below), two rounds, all must-fix items applied, scripts re-run, VERIFY PASS.

## Decisions by consensus (no question to Brando)

| Question | Decision and why |
|---|---|
| Run g1 seeds 1-2 on shared GPUs that have 37-54 GB free next to other users' jobs? | No. The repo's own launcher rule requires a free GPU; co-locating would slow or risk other users' jobs. |
| Run on mercury 16 GB cards with a smaller micro-batch? | No. That changes the frozen suite.json (a protocol amendment) and would take roughly 40+ GPU-hours; not worth it for a non-headline gate. |
| Deliver the verdict without the GPU runs? | Yes, per the brief: best-supported verdict now, with the missing runs and their cost stated. |
| Reviewer disagreement | None material. Both reviewers gave PASS WITH FIXES with overlapping findings (06 pure vs full-stratum contrast, verify32.py gate bug, width-trend overclaim, g1 A1 framing). Union of fixes applied. |

## Mega QA

| Check | Who | Result |
|---|---|---|
| verify32.py | script | VERIFY PASS (exit 0): points to 1e-9, interval ends within 0.1 point, frozen gates, largest-width lower bounds, width slopes |
| Independent recompute | two scripts on two different committed tables | 03, 04, 05, 06 frozen gates reproduced to 1e-9 |
| Round 1 review | Cursor CLI (cursor-agent, local, sandbox, read-only) | PASS WITH FIXES, 6 must-fix + 1 nice-to-have; all applied (qa/cursor_review_round1.md) |
| Round 1 review | Gemini (agy, gemini-4-carbon-high, effort high, plan mode) | PASS WITH FIXES, 7 must-fix + 1 nice-to-have; all applied (qa/gemini_review_round1.md) |
| Round 2 review | Cursor CLI | PASS WITH FIXES, 5 small items; all applied (qa/cursor_review_round2.md) |
| Round 2 review | Gemini (agy, gemini-4-carbon-high) | PASS, 0 must-fix; two micro-notes applied (seed difference -2.05 from item counts; docstring) (qa/gemini_review_round2.md) |

Reviewer prompts were written in Brando's voice (qa/prompt*.md).

Cursor round 2 re-check of the final text (after its own 5 fixes) was not re-run; Gemini round 2 reviewed the final text and passed.

## Compute

CPU only (box, about 1 minute in total). 0 GPU-hours. QA on the Mac with Cursor CLI and agy (Brando's own accounts).

**TLDR-end:** [the-difficulty-confound: Exp 32 CKPT] CPU-only pooled verdict; SNAP fully occupied by other users 17:20-17:45 PST so no GPU runs; two-round Cursor + Gemini QA, all fixes applied, VERIFY PASS.
