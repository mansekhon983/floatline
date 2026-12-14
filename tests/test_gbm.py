"""The boosted baseline obeys the same time boundaries as the network."""
from datetime import date, timedelta
import unittest

import numpy as np

from floatline import gbm


class BoostedBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dates = [date(2023, 11, 20) + timedelta(days=i) for i in range(164)]
        rng = np.random.default_rng(15)
        weekly = rng.uniform(0.35, 1.6, (7, 3))
        cls.values = rng.poisson(weekly[np.arange(164) % 7] * [100, 7000, 0])
        cls.cut = 140
        cls.q, cls.info = gbm.fit_predict(cls.values, cls.dates, cls.cut)

    def test_shape_order_and_inactive_site(self):
        self.assertEqual(self.q.shape, (24, 3, 3))
        self.assertTrue(np.isfinite(self.q).all() and (self.q >= 0).all())
        self.assertTrue((np.diff(self.q, axis=-1) >= 0).all())
        np.testing.assert_array_equal(self.q[:, 2], 0)
        self.assertTrue(all(1 <= r <= gbm.MAX_ROUNDS for r in self.info["rounds"].values()))

    def test_deterministic(self):
        q, info = gbm.fit_predict(self.values, self.dates, self.cut)
        self.assertEqual(info, self.info)
        np.testing.assert_array_equal(q, self.q)

    def test_changing_outcomes_cannot_affect_earlier_or_same_day(self):
        changed = self.values.copy()
        changed[self.cut + 4:] = 99_000_000
        q, info = gbm.fit_predict(changed, self.dates, self.cut)
        self.assertEqual(info, self.info)
        np.testing.assert_array_equal(q[:5], self.q[:5])
        self.assertFalse(np.array_equal(q[5:], self.q[5:]))


if __name__ == "__main__":
    unittest.main()
