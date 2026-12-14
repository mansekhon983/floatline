"""Gaps in NN5 are filled from earlier observations only."""
import unittest

import numpy as np

from floatline.nn5 import causal_fill, parse


class CausalFillTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.x = rng.uniform(1, 10, (120, 3))
        self.x[[30, 31, 77, 100], [0, 1, 2, 0]] = np.nan

    def test_uses_median_of_previous_observed_same_weekdays(self):
        filled, missing = causal_fill(self.x)
        self.assertEqual(int(missing.sum()), 4)
        self.assertTrue(np.isfinite(filled).all())
        np.testing.assert_array_equal(filled[~missing], self.x[~missing])
        self.assertEqual(filled[100, 0], np.median(self.x[[93, 86, 79, 72, 65, 58, 51, 44], 0]))

    def test_future_values_do_not_change_filled_values(self):
        filled, _ = causal_fill(self.x)
        changed = self.x.copy()
        changed[78:] *= 1000
        later, _ = causal_fill(changed)
        np.testing.assert_array_equal(filled[:78], later[:78])

    def test_leading_gap_without_history_fails(self):
        x = self.x.copy()
        x[0, 1] = np.nan
        with self.assertRaises(ValueError):
            causal_fill(x)

    def test_rejects_unexpected_archive(self):
        with self.assertRaises(ValueError):
            parse(b"not the archive")


if __name__ == "__main__":
    unittest.main()
