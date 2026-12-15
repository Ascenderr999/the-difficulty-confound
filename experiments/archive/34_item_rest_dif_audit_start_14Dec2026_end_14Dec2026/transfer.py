"""Cross-history prediction for fixed items with entire seeds held out."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from audit import CHECKPOINTS, UPSTREAM, load_matrix
from trace_case import METADATA


def inputs(repo, dataset, step):
    root = repo / "experiments" / UPSTREAM
    receipt = json.loads((root / "ARTIFACT_SHA256.json").read_text())
    receipt = receipt.get("sha256", receipt.get("files", receipt))
    mixes = [10, 30, 50, 70, 90] if dataset == "D1" else [10, 20, 50, 80, 90]
    rows = []
    for mix in mixes:
        path = root / "data" / "matrices" / f"{dataset}_m0.{mix}_c{step}.npz"
        m = load_matrix(path, receipt)
        if not rows:
            ref = m
            seeds = np.unique(m["seeds"])
            widths = np.unique(m["widths"])
            assert len(seeds) == 8 and len(widths) == 5
            assert len(np.unique(m["item_id"])) == len(m["item_id"])
            for s in seeds:
                np.testing.assert_array_equal(np.sort(m["widths"][m["seeds"] == s]), widths)
        for key in ("seeds", "widths", "strata", "item_id"):
            np.testing.assert_array_equal(m[key], ref[key])
        assert np.isin(m["Y"], [0, 1]).all()
        rows.append([m["Y"][m["seeds"] == s].sum(axis=0, dtype=int) for s in seeds])
    cells = ref["strata"]
    if dataset != "D1":
        prefix = "06" if dataset == "D2" else "07"
        folder, = (repo / "experiments/archive").glob(prefix + "_*")
        digest = json.loads((folder / "ARTIFACT_SHA256.json").read_text())[str(METADATA)]
        if hashlib.sha256((folder / METADATA).read_bytes()).hexdigest() != digest:
            raise ValueError("Incorrect item metadata")
        with np.load(folder / METADATA, allow_pickle=False) as meta:
            np.testing.assert_array_equal(meta["test"], ref["item_id"])
            cells = meta["cell"][ref["item_id"]]
            np.testing.assert_array_equal(np.isin(cells, [0, 3]), ref["strata"])
    return np.array(rows), cells, seeds


def predict(rows, cells, test, shuffle=None):
    """Training features use only the non-test seeds. Each cell gets its own fit."""
    train = np.delete(rows, test, axis=1)
    total = train.sum(axis=1)
    low, inner_low, balanced, inner_high, high = total / (5 * train.shape[1])
    target = inner_high - inner_low
    outer = high - low
    pred = np.empty((4, len(cells)))
    for c in np.unique(cells):
        mask = cells == c
        b = balanced[mask]
        x = outer[mask].copy()
        if shuffle is not None:
            for value in np.unique(b):
                x[b == value] = shuffle.permutation(x[b == value])
        base = np.vander(b, 4, increasing=True)
        y = target[mask]
        pred[0, mask] = y.mean()
        for i, design in enumerate((base, np.column_stack((base, x))), 1):
            pred[i, mask] = design @ np.linalg.lstsq(design, y, rcond=None)[0]
        pred[3, mask] = y
    return pred


def evaluate(rows, cells, shuffle=None):
    scores = []
    for i in range(rows.shape[1]):
        pred = predict(rows, cells, i, shuffle)
        truth = (rows[3, i] - rows[1, i]) / 5
        scores.append(np.mean((pred - truth)**2, axis=1))
    return np.array(scores)


def gain(scores):
    avg = scores.mean(axis=0)
    return 100 * (1 - avg[2] / avg[1])


def run(repo, out):
    rng = np.random.default_rng(341215)
    with (out / "transfer.csv").open("w", newline="") as f, (out / "folds.csv").open("w", newline="") as g:
        summary, folds = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n")
        summary.writerow(["dataset", "step", "cell_mse", "balanced_mse", "outer_added_mse",
                          "inner_mean_mse", "gain_pct", "wins", "delete_min_pct", "delete_max_pct",
                          "shuffle_mean_pct", "shuffle_max_pct"])
        folds.writerow(["dataset", "step", "seed", "cell_mse", "balanced_mse", "outer_added_mse",
                        "inner_mean_mse", "delete_gain_pct"])
        for ds, steps in CHECKPOINTS.items():
            for step in steps:
                rows, cells, seeds = inputs(repo, ds, step)
                scores = evaluate(rows, cells)
                delete = [gain(evaluate(np.delete(rows, j, axis=1), cells)) for j in range(8)]
                shuffled = [gain(evaluate(rows, cells, rng)) for _ in range(100)]
                summary.writerow([ds, step, *scores.mean(axis=0), gain(scores),
                                  sum(scores[:, 2] < scores[:, 1]), min(delete), max(delete),
                                  np.mean(shuffled), max(shuffled)])
                for seed, score, removed in zip(seeds, scores, delete):
                    folds.writerow([ds, step, seed, *score, removed])
                f.flush()


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
