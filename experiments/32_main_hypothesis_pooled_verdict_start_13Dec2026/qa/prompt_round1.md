hey, Brando here. my PhD defense is done and I want to close out the-difficulty-confound (github.com/brando90/the-difficulty-confound). I need you to be a tough, honest reviewer of Experiment 32, the pooled verdict on the project's main hypothesis, before it gets committed to main. Don't be nice, find the mistakes.

Main hypothesis: observed task difficulty depends on training history/exposure, not just intrinsic hardness. The paper (TMLR draft, abstract and limitations in qa/src/ctx/) operationalises it as: on exact 3-digit addition, changing only the training mixture reverses which items look harder (frozen gate: >=10 pp lead each way, 95% seed-block bootstrap lower bound > 0).

Everything is in this folder (read-only, don't edit anything):
- qa/exp32/results.md  <- the write-up you are reviewing (verdict, gate table, recompute table, width trend, what didn't run)
- qa/exp32/recompute32.py, bits_reversal32.py, verify32.py and qa/exp32/results/*.json  <- the analysis code and outputs
- qa/src/archive/0{3,4,5,6}_*/  <- the committed source tables (intervention_summary.json = frozen numbers, intervention_seed_width.csv, test_metrics.csv)
- qa/src/ctx/  <- Exp 28 (g1 seed-0 LLM preview), g1 3-seed regrade, g1 PLAN with frozen gates A1-A3b, Exp 31 IRT results, abstract and limitations

Please check, concretely:
1. Does every number in results.md match the JSON outputs / source files? List any mismatch with the exact line.
2. Is the code correct? e.g. bits_reversal32.py picks "common" vs "rare" stratum by stratum_fraction at the final step, leads = acc(common)-acc(rare) and bits(rare)-bits(common); recompute32.py averages widths within seed and resamples seeds. Any bug, wrong sign, wrong step, wrong stratum?
3. Is the verdict justified: "CONFIRMED on controlled addition, NOT ESTABLISHED for real LLMs"? Is anything overclaimed or underclaimed? Is calling the width trend exploratory honest enough? Is the largest-width bits result being oversold?
4. Is the g1 LLM summary faithful to the frozen PLAN gates (A1 needs >=3 pp, lower bound > 0, all seeds > 0)? Is "NOT SUPPORTED where measured" fair given the 3-seed check was at 10M tokens, not the frozen 40M main tier?
5. Publishability: is this ready for an arXiv preprint? For a Stanford SDR deposit? For TMLR? What concretely is left?

Output format: a verdict line first (PASS, PASS WITH FIXES, or FAIL), then numbered findings each tagged [must-fix] or [nice-to-have] with the exact proposed edit, then a short publishability paragraph. Keep it tight.
