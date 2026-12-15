#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
a="$(cd "$(dirname "$0")" && pwd)"
out="${1:?provide a fresh output directory outside the experiment}"
mkdir "$out"
python -B -m unittest discover -s "$a" -v
python -B "$a/audit.py" . "$out"
python -B "$a/trace_case.py" . "$out" > "$out/case_D3.json"
for name in influence transfer strict; do
    python -B "$a/$name.py" . "$out"
done
for file in "$a"/results/*; do
    cmp "$file" "$out/$(basename "$file")"
done
python -B "$a/plot.py" . "$out" "$out/terminal_dif_audit.png"
python -B "$a/plot_transfer.py" "$out"
echo "All numerical receipts reproduced."
