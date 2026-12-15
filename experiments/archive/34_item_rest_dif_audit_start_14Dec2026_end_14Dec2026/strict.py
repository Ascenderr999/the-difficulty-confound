"""Double holdout: unseen seed and unseen answer class for inner labels."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq

from audit import CHECKPOINTS, UPSTREAM, load_matrix
from transfer import inputs
from trace_case import METADATA


def crossfit(rows, cells, answers, test, nwidth, verify=False):
    train = np.delete(rows, test, axis=1).mean(axis=1) / nwidth
    lo, a, b, d, hi = train
    pooled = (lo + hi) / 2
    design = np.column_stack([np.ones_like(b), b, b**2, b**3, pooled, pooled**2,
                              pooled**3, pooled*b, abs(hi-lo), hi-lo])
    y = d - a
    predictions = np.full((5, len(cells)), np.nan)
    for c in np.unique(cells):
        for fold in range(5):
            fit = (cells == c) & (answers % 5 != fold)
            evaluate = (cells == c) & (answers % 5 == fold)
            if not evaluate.any():
                continue
            if not fit.any():
                raise ValueError("Empty fit split")
            for j, size in enumerate([4, 8, 9, 10, 9]):
                if j == 4:
                    design_only = design[:, [0, 1, 2, 3, 4, 5, 6, 7, 9]]
                else:
                    design_only = design
                coef = np.linalg.lstsq(design_only[fit, :size], y[fit], rcond=None)[0]
                predictions[j, evaluate] = design_only[evaluate, :size] @ coef
                if verify:
                    other = lstsq(design_only[fit, :size], y[fit], lapack_driver="gelsy")[0]
                    np.testing.assert_allclose(predictions[j, evaluate],
                                               design_only[evaluate, :size] @ other, atol=1e-8, rtol=0)
    assert np.isfinite(predictions).all()
    return predictions


def run(repo, out):
    root = repo / "experiments" / UPSTREAM
    receipt = json.loads((root / "ARTIFACT_SHA256.json").read_text())
    receipt = receipt.get("sha256", receipt.get("files", receipt))
    draws = np.random.default_rng(341216).integers(8, size=(20000, 8))
    with (out / "strict.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["dataset", "step", "omit_width", "balanced_mse", "pooled_mse",
                         "absolute_mse", "both_mse", "signed_only_mse", "absolute_vs_pooled_pct", "absolute_wins",
                         "gain_over_absolute_pct", "wins_over_absolute", "lo", "hi", "delete_min", "delete_max",
                         "both_vs_pooled_pct", "both_lo", "both_hi", "both_wins",
                         "minority_nonzero_pct"])
        for ds, steps in CHECKPOINTS.items():
            folder, = (repo / "experiments/archive").glob({"D1":"03", "D2":"06", "D3":"07"}[ds] + "_*")
            path = folder / METADATA
            expected = "580ca9e3f0570a1feae806b6a360ae74d0c251d33df56674bb7785036b97914e" if ds == "D1" else json.loads(
                (folder / "ARTIFACT_SHA256.json").read_text())[str(METADATA)]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
            with np.load(path, allow_pickle=False) as m:
                ids = m["test"]
                answers = m["a"][ids].astype(int) + m["b"][ids].astype(int)
            for step in steps:
                rows, cells, seeds = inputs(repo, ds, step)
                mixes = [10, 30, 50, 70, 90] if ds == "D1" else [10, 20, 50, 80, 90]
                matrices = [load_matrix(root / "data/matrices" / f"{ds}_m0.{m}_c{step}.npz",
                                        receipt) for m in mixes]
                np.testing.assert_array_equal(ids, matrices[0]["item_id"])
                for omit in [None, *np.unique(matrices[0]["widths"])]:
                    r = rows.copy()
                    nwidth = 5
                    if omit is not None:
                        nwidth -= 1
                        for k, m in enumerate(matrices):
                            keep = m["widths"] == omit
                            r[k] -= m["Y"][keep][np.argsort(m["seeds"][keep])].astype(int)
                    errors = losses(r, cells, answers, nwidth, verify=omit is None)
                    mse = errors.mean(axis=0)
                    ci = np.percentile(gain(errors[draws].mean(axis=1)), [2.5, 97.5])
                    delete = []
                    if omit is None:
                        for j in range(len(seeds)):
                            reduced = np.delete(r, j, axis=1)
                            delete.append(gain(losses(reduced, cells, answers, nwidth).mean(axis=0)))
                    boot = errors[draws].mean(axis=1)
                    overall_ci = np.percentile(100*(1-boot[:, 3]/boot[:, 1]), [2.5, 97.5])
                    diff = (r[4] - r[0]).sum(axis=0)
                    minority = sum(min(sum(diff[cells == c] > 0), sum(diff[cells == c] < 0))
                                   for c in np.unique(cells))
                    writer.writerow([ds, step, omit or "none", *mse, 100*(1-mse[2]/mse[1]),
                                     sum(errors[:, 2] < errors[:, 1]), gain(mse),
                                     sum(errors[:, 3] < errors[:, 2] - 1e-12), *ci,
                                     min(delete, default=""), max(delete, default=""),
                                     100*(1-mse[3]/mse[1]), *overall_ci,
                                     sum(errors[:, 3] < errors[:, 1]),
                                     100*minority/max(1, np.count_nonzero(diff))])
                    stream.flush()


def gain(mse):
    return 100 * (1 - mse[..., 3] / mse[..., 2])


def losses(rows, cells, answers, nwidth, verify=False):
    errors = []
    for i in range(rows.shape[1]):
        pred = crossfit(rows, cells, answers, i, nwidth, verify)
        truth = (rows[3, i] - rows[1, i]) / nwidth
        errors.append(np.mean((pred - truth)**2, axis=1))
    return np.array(errors)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
