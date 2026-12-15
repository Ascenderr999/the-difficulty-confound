"""Audit the Experiment 31 group DIF diagnostics using its saved test matrices."""
import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import expit, log_expit

UPSTREAM = "31_irt_difficulty_invariance_across_training_histories_start_11Dec2026"
CHECKPOINTS = {"D1": (300, 1000, 3000), "D2": (300, 1000, 3000), "D3": (0, 100, 300, 1000)}
TERMINAL = {"D1": 3000, "D2": 3000, "D3": 1000}


def score_matrix(y, keep, leave_item_out):
    scores = np.broadcast_to(y[:, keep].sum(axis=1, keepdims=True), y.shape)
    return scores - y * keep if leave_item_out else scores


def mh_statistics(y, group, scores):
    edges = np.quantile(scores, [0.2, 0.4, 0.6, 0.8], axis=0)
    bins = (scores[None, :, :] >= edges[:, None, :]).sum(axis=0)
    observed_minus_expected = np.zeros(y.shape[1])
    variance = np.zeros(y.shape[1])
    for index in range(5):
        inside = bins == index
        n1 = (inside & group[:, None]).sum(axis=0)
        n0 = (inside & ~group[:, None]).sum(axis=0)
        n = n0 + n1
        correct = (inside * y).sum(axis=0)
        correct1 = (inside * group[:, None] * y).sum(axis=0)
        informative = (n1 > 0) & (n0 > 0)
        safe_n = np.maximum(n, 2)
        observed_minus_expected += np.where(informative, correct1 - n1 * correct / safe_n, 0)
        variance += np.where(informative, n1 * n0 * correct * (n - correct) /
                             (safe_n ** 2 * (safe_n - 1)), 0)
    numerator = np.maximum(np.abs(observed_minus_expected) - 0.5, 0) ** 2
    return np.divide(numerator, variance, out=np.zeros_like(numerator), where=variance > 0)


def logistic_ll(design, y):
    """Same weak-ridge fitting and nominal likelihood ratio as the original routine."""
    n_items, _, n_coef = design.shape
    ridge = 1e-6
    penalty = ridge * np.eye(n_coef)[None]
    beta = np.zeros((n_items, n_coef))
    for _ in range(25):
        eta = np.einsum("jnp,jp->jn", design, beta)
        p = expit(eta)
        weight = np.maximum(p * (1 - p), 1e-9)
        gradient = np.einsum("jnp,jn->jp", design, y.T - p) - ridge * beta
        information = np.einsum("jnp,jn,jnq->jpq", design, weight, design) + penalty
        step = np.linalg.solve(information, gradient[:, :, None])[:, :, 0]
        beta += np.clip(step, -5, 5)
        if np.max(np.abs(step)) < 1e-8:
            break
    eta = np.einsum("jnp,jp->jn", design, beta)
    return (y.T * log_expit(eta) + (1 - y.T) * log_expit(-eta)).sum(axis=1)


def logistic_pvalues(y, group, scores):
    standardized = (scores - scores.mean(axis=0)) / (scores.std(axis=0) + 1e-12)
    g = np.broadcast_to(group[:, None], y.shape)
    design = np.stack((np.ones_like(standardized), standardized, g, g * standardized), axis=2)
    design = design.transpose(1, 0, 2)
    delta = logistic_ll(design, y) - logistic_ll(design[:, :, :2], y)
    return stats.chi2.sf(np.maximum(2 * delta, 0), 2)


def two_pass(y, group, leave_item_out, logistic=True):
    keep = np.ones(y.shape[1], dtype=bool)
    first = mh_statistics(y, group, score_matrix(y, keep, leave_item_out))
    keep = stats.chi2.sf(first, 1) >= 0.01
    if keep.sum() < 10:
        keep[:] = True
    scores = score_matrix(y, keep, leave_item_out)
    stat = mh_statistics(y, group, scores)
    result = {"stat": stat, "mh": stats.chi2.sf(stat, 1), "removed": int((~keep).sum())}
    if logistic:
        result["lr"] = logistic_pvalues(y, group, scores)
    return result


def paired_randomization(y, group, seeds, observed):
    unique = np.unique(seeds)
    item_ge = np.zeros(y.shape[1], dtype=int)
    max_ge = np.zeros_like(item_ge)
    for assignment in itertools.product((False, True), repeat=len(unique)):
        swapped = group ^ np.isin(seeds, unique[np.asarray(assignment)])
        statistic = two_pass(y, swapped, True, logistic=False)["stat"]
        item_ge += statistic >= observed - 1e-12
        max_ge += statistic.max() >= observed - 1e-12
    n = 2 ** len(unique)
    return item_ge / n, max_ge / n


def holm_flags(p):
    order = np.argsort(p, kind="stable")
    flags = np.zeros(len(p), dtype=bool)
    for rank, item in enumerate(order):
        if p[item] > 0.05 / (len(p) - rank):
            break
        flags[item] = True
    return flags


def load_matrix(path, receipts):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    relative = "data/matrices/" + path.name
    if digest != receipts[relative]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    with np.load(path, allow_pickle=False) as matrix:
        return {key: matrix[key] for key in ("Y", "seeds", "widths", "strata", "item_id")}


def load_pair(root, dataset, step, receipts):
    matrices = [load_matrix(root / "data" / "matrices" / f"{dataset}_m{mix}_c{step}.npz",
                            receipts) for mix in ("0.10", "0.90")]
    low, high = matrices
    for key in ("seeds", "widths", "strata", "item_id"):
        np.testing.assert_array_equal(low[key], high[key])
    seeds = np.tile(low["seeds"], 2)
    y = np.vstack([low["Y"], high["Y"]]).astype(float)
    group = np.repeat([False, True], len(low["seeds"]))
    _, counts = np.unique(low["seeds"], return_counts=True)
    if (len(counts) != 8 or not np.all(counts == 5) or y.shape[0] != 80 or
            len(np.unique(low["item_id"])) != y.shape[1] or not np.isin(y, (0, 1)).all()):
        raise ValueError(f"Unexpected seed or item structure for {dataset}/{step}")
    return low, high, y, group, seeds


def run(root, out):
    spec = importlib.util.spec_from_file_location("original_irt_core", root / "code" / "irt_core.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    raw_receipts = json.loads((root / "ARTIFACT_SHA256.json").read_text())
    receipts = raw_receipts.get("sha256", raw_receipts.get("files", raw_receipts))
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for dataset, steps in CHECKPOINTS.items():
        for step in steps:
            low, high, y, group, seeds = load_pair(root, dataset, step, receipts)
            legacy = two_pass(y, group, False)
            revised = two_pass(y, group, True)
            reference = original.dif_suite(low["Y"], high["Y"])
            summary = {"dataset": dataset, "checkpoint": step, "n_items": y.shape[1],
                       "legacy_removed": legacy["removed"], "rest_removed": revised["removed"]}
            item_data = {"item_id": low["item_id"], "stratum": low["strata"]}
            for key in ("mh", "lr"):
                np.testing.assert_allclose(legacy[key], reference["p_" + key], rtol=0, atol=1e-7)
                old, new = legacy[key] < 0.05, revised[key] < 0.05
                summary[key] = {"legacy_nominal": int(old.sum()), "rest_nominal": int(new.sum()),
                                "gained": int((new & ~old).sum()), "lost": int((old & ~new).sum()),
                                "legacy_holm": int(holm_flags(legacy[key]).sum()),
                                "rest_holm": int(holm_flags(revised[key]).sum())}
                item_data[key + "_legacy_p"] = legacy[key]
                item_data[key + "_rest_p"] = revised[key]
            if step == TERMINAL[dataset]:
                p, adjusted = paired_randomization(y, group, seeds, revised["stat"])
                summary["paired"] = {"assignments": 256, "nominal": int((p <= 0.05).sum()),
                                     "max_statistic": int((adjusted <= 0.05).sum())}
                item_data["paired_p"] = p
                item_data["paired_max_p"] = adjusted
            with (out / f"{dataset}_{step}.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(item_data)
                writer.writerows(zip(*item_data.values()))
            records.append(summary)
            print(json.dumps(summary), flush=True)
    (out / "summary.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.repo / "experiments" / UPSTREAM, args.output)
