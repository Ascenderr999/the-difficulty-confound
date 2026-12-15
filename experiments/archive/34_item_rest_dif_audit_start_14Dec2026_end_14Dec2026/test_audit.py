"""Deterministic regression checks with small independent scalar calculations."""
import unittest

import numpy as np
from scipy import stats

from audit import holm_flags, mh_statistics, paired_randomization, score_matrix, two_pass


class AuditTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(31034)
        self.y = rng.integers(0, 2, size=(24, 18)).astype(float)
        self.group = np.repeat([False, True], 12)

    def test_target_cannot_change_its_matching_covariate(self):
        keep = np.arange(18) % 3 != 0
        for column in (0, 1):
            mutated = self.y.copy()
            mutated[4, column] = 1 - mutated[4, column]
            np.testing.assert_array_equal(score_matrix(self.y, keep, True)[:, column],
                                          score_matrix(mutated, keep, True)[:, column])
        self.assertFalse(np.array_equal(score_matrix(self.y, keep, True),
                                        score_matrix(self.y, keep, False)))

    def test_mh_agrees_with_explicit_two_by_two_tables(self):
        scores = score_matrix(self.y, np.ones(18, dtype=bool), True)
        expected = []
        for j, score in enumerate(scores.T):
            bins = np.searchsorted(np.quantile(score, [0.2, 0.4, 0.6, 0.8]), score, side="right")
            residual = variance = 0.0
            for k in set(bins):
                indices = bins == k
                table = np.array([[np.count_nonzero(indices & (self.group == label) &
                                                    (self.y[:, j] == answer))
                                   for answer in (0, 1)] for label in (0, 1)])
                size = table.sum()
                if size < 2:
                    continue
                residual += table[1, 1] - table[1].sum() * table[:, 1].sum() / size
                variance += np.prod(table.sum(0)) * np.prod(table.sum(1)) / (size**2 * (size - 1))
            expected.append(max(abs(residual) - 0.5, 0)**2 / variance if variance else 0.0)
        np.testing.assert_allclose(mh_statistics(self.y, self.group, scores), expected, atol=1e-12)

    def test_item_order_and_history_relabeling(self):
        first = two_pass(self.y, self.group, True)
        reversed_result = two_pass(self.y[:, ::-1], ~self.group, True)
        for key in ("mh", "lr"):
            np.testing.assert_allclose(first[key], reversed_result[key][::-1], atol=1e-9)

    def test_paired_enumeration_includes_identity_and_complement(self):
        seeds = np.tile(np.repeat([0, 1, 2], 4), 2)
        observed = two_pass(self.y, self.group, True, logistic=False)["stat"]
        item, maximum = paired_randomization(self.y, self.group, seeds, observed)
        self.assertTrue(np.all(maximum >= item))
        self.assertTrue(np.all(item >= 2 / 8))
        self.assertTrue(np.all(item * 8 == np.rint(item * 8)))
        sparse = np.zeros_like(self.y)
        p, pmax = paired_randomization(sparse, self.group, seeds, np.zeros(sparse.shape[1]))
        np.testing.assert_array_equal(p, np.ones(sparse.shape[1]))
        np.testing.assert_array_equal(pmax, p)

    def test_holm_stops_at_first_failed_rank(self):
        np.testing.assert_array_equal(holm_flags(np.array([0.03, 0.014, 0.001, 0.1])),
                                      [False, True, True, False])

if __name__ == "__main__":
    unittest.main()
