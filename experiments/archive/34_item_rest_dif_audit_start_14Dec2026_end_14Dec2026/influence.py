"""Recompute the full D3 item-rest maximum reference with each seed omitted."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from audit import UPSTREAM, load_pair, paired_randomization, two_pass


def run(repo, out):
    root = repo / "experiments" / UPSTREAM
    receipt = json.loads((root / "ARTIFACT_SHA256.json").read_text())
    low, _, y, g, seeds = load_pair(root, "D3", 1000, receipt.get("sha256", receipt.get("files", receipt)))
    j = np.flatnonzero(low["item_id"] == 100295).item()
    with (out / "influence.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["omitted_seed", "gap", "max_p", "flags", "assignments"])
        for seed in np.unique(seeds):
            k = seeds != seed
            stat = two_pass(y[k], g[k], True, logistic=False)["stat"]
            _, p = paired_randomization(y[k], g[k], seeds[k], stat)
            writer.writerow([seed, y[k & g, j].mean() - y[k & ~g, j].mean(), p[j],
                             (p <= .05).sum(), 2 ** len(np.unique(seeds[k]))])
            stream.flush()


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
