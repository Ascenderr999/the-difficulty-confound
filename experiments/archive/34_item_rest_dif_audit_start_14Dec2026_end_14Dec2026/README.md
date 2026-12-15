# Experiment 34 · Cross-history prediction and item-rest DIF audit

**Start with [the prediction results](TRANSFER.md).** Does knowing which training history favors a given addition problem help once we know the size of its accuracy gap? On D2 at step 300, supplying direction reduces held-out prediction error by 4.53% beyond magnitude alone. The extra benefit vanishes at the later checkpoints. This exploratory comparison holds out entire seeds and answer classes for inner labels.

From the repository root, run the entire analysis with a fresh output directory. Numerical file comparisons use the environment below and require matching numerical libraries for byte identity.

```bash
bash experiments/archive/34_item_rest_dif_audit_start_14Dec2026_end_14Dec2026/reproduce.sh /tmp/experiment34-new
```

## Original audit

Retrospective reanalysis of Experiment 31's held-out addition responses. Amendment 4 records that the implemented matching covariate can contain the response being tested. This companion quantifies the effect of excluding that response and adds a paired seed-block reference for the Mantel–Haenszel statistic. It preserves the frozen prior results.

- [Analysis plan](PROTOCOL.md)
- [Results and interpretation](results.md)
- [Machine-readable summary](results/summary.json)
- [D3 item trace](results/case_D3.json)

## Reproduce the original audit separately

Use an original checkout of commit `e6a4186e7c37d5c39ce547b4a131541931d6ed59` plus this folder. The analysis verified the original SHA-256 entries for all twenty response matrices before using them. The environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8 (figure only). CPU only, with one BLAS thread. No training or inference calls.

Run from the repository root.

```bash
audit=experiments/archive/34_item_rest_dif_audit_start_14Dec2026_end_14Dec2026
OPENBLAS_NUM_THREADS=1 python -B -m unittest discover -s "$audit" -v
OPENBLAS_NUM_THREADS=1 python -B "$audit/audit.py" . /tmp/item-rest-audit
python -B "$audit/trace_case.py" . /tmp/item-rest-audit > /tmp/item-rest-audit/case_D3.json
python -B "$audit/plot.py" . /tmp/item-rest-audit /tmp/item-rest-audit/terminal_dif_audit.png
cmp "$audit/results/summary.json" /tmp/item-rest-audit/summary.json
cmp "$audit/results/case_D3.json" /tmp/item-rest-audit/case_D3.json
```

The command also writes one per-item CSV per checkpoint. The accompanying review bundle includes all ten tables. All contrast queries are based on saved model responses. The exact randomization enumerates the eight paired seed blocks for each terminal checkpoint.
