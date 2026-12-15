import unittest

import numpy as np

from strict import crossfit
from transfer import predict


class TransferTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3413)
        self.rows = rng.integers(0, 6, (5, 8, 200))
        self.cells = np.arange(200) % 2
        self.answers = np.arange(200) // 2

    def strict(self, r):
        return crossfit(r, self.cells, self.answers, 3, 5, verify=True)

    def test_no_held_seed_features_or_labels(self):
        r = self.rows.copy()
        r[:, 3] = 5 - r[:, 3]
        np.testing.assert_array_equal(self.strict(r), self.strict(self.rows))
        np.testing.assert_array_equal(predict(r, self.cells, 3), predict(self.rows, self.cells, 3))

    def test_no_inner_labels_from_held_answer_class(self):
        r = self.rows.copy()
        mask = self.answers % 5 == 2
        for k in (1, 3):
            r[k][:, mask] = 5 - r[k][:, mask]
        np.testing.assert_array_equal(self.strict(r)[:, mask], self.strict(self.rows)[:, mask])

    def test_exchange_outer_is_reparameterization(self):
        r = self.rows.copy()
        r[[0, 4]] = r[[4, 0]]
        np.testing.assert_allclose(self.strict(r), self.strict(self.rows), atol=1e-10)

    def test_zero_target_and_collinearity(self):
        r = self.rows.copy()
        r[3] = r[1]
        r[4] = r[0]
        np.testing.assert_array_equal(self.strict(r), 0)

    def test_exact_signed_transfer(self):
        r = self.rows.copy()
        r[1], r[3] = r[0], r[4]
        expected = np.delete(r[4]-r[0], 3, axis=0).mean(axis=0)/5
        np.testing.assert_allclose(self.strict(r)[3], expected, atol=1e-10)

    def test_g6a_shared_exposure_identity_and_negative_control(self):
        rng = np.random.default_rng(3106)
        for _ in range(32):
            theta = rng.normal(size=(40, 1))
            a = np.exp(rng.normal(0, .4, 120))
            c = rng.normal(size=120)
            x = rng.normal(size=3)[rng.integers(3, size=120)]
            g, h = rng.normal(size=2)
            y = rng.integers(2, size=(40, 120))
            shifted = c + (h - g)*x/a
            original = a*(theta-c) + g*x
            alternative = a*(theta-shifted) + h*x
            np.testing.assert_allclose(original, alternative, atol=1e-12, rtol=0)
            def ll(z):
                return y*z - np.logaddexp(0., z)
            np.testing.assert_allclose(ll(original), ll(alternative), atol=1e-12, rtol=0)
            self.assertAlmostEqual(ll(original).sum(), ll(alternative).sum(), places=9)
            varied = x + rng.normal(size=theta.shape)
            self.assertFalse(np.allclose(a*(theta-c)+g*varied, a*(theta-shifted)+h*varied))
