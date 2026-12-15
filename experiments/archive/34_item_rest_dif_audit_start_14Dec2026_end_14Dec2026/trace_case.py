"""Trace the sole terminal D3 max-statistic flag to its original operands."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from audit import CHECKPOINTS, UPSTREAM

SOURCE = Path("experiments/archive/07_prequential_mdl_and_length_transfer")
METADATA = Path("expt_v1/results/heldout_items.npz")


def trace(repo, results):
    with (results / "D3_1000.csv").open() as stream:
        flags = [r for r in csv.DictReader(stream) if float(r["paired_max_p"]) <= 0.05]
    if len(flags) != 1:
        raise ValueError(f"Expected one terminal D3 flag, found {len(flags)}")
    case = flags[0]
    item_id = int(case["item_id"])
    path = repo / SOURCE / METADATA
    expected = json.loads((repo / SOURCE / "ARTIFACT_SHA256.json").read_text())[str(METADATA)]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    with np.load(path, allow_pickle=False) as fields:
        a, b, cell = (int(fields[k][item_id]) for k in ("a", "b", "cell"))
        if item_id not in fields["test"]:
            raise ValueError("Item is absent from the original test IDs")
    incoming = 0
    carries = []
    for place in (1, 10, 100):
        incoming = ((a // place) % 10 + (b // place) % 10 + incoming) // 10
        carries.append(incoming)
    counts = []
    for step in CHECKPOINTS["D3"]:
        for mix in ("0.10", "0.90"):
            file = repo / "experiments" / UPSTREAM / "data" / "matrices" / f"D3_m{mix}_c{step}.npz"
            with np.load(file, allow_pickle=False) as m:
                j = np.flatnonzero(m["item_id"] == item_id).item()
                by_width = {int(w): int(m["Y"][m["widths"] == w, j].sum()) for w in np.unique(m["widths"])}
            counts.append({"step": step, "history": mix, "correct_out_of_40": sum(by_width.values()),
                           "correct_out_of_8_by_width": by_width})
    return {"item_id": item_id, "operands": [a, b], "answer": a + b, "design_cell": cell,
            "decimal_carries_ones_to_hundreds": carries, "terminal_paired_max_p": float(case["paired_max_p"]),
            "counts": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(trace(args.repo, args.results), indent=2))
