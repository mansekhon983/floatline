"""Check the independent quantile definition and temporal semantics."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from floatline import seasonal
from floatline.seasonal import weekday_quantiles


def reference(panel, start, weeks):
    lags = 7 * np.arange(1, weeks + 1)
    return np.stack([
        np.quantile(panel[t - lags], (0.1, 0.5, 0.9), axis=0, method="linear").T
        for t in range(start, len(panel))
    ])


class WeekdayQuantiles(unittest.TestCase):
    def check_against_definition(self, backend):
        rng = np.random.default_rng(51)
        # Ties exercise removal of repeated values. Reverse columns to test strides.
        panel = rng.integers(0, 10, size=(445, 12)).astype(float)
        panel[:, 0] = 0
        panel[:, 5:] = rng.uniform(0, 1e9, size=panel[:, 5:].shape)
        panel = panel[:, ::-1]
        original = panel.copy()
        for weeks, start in [(1, 7), (2, 16), (8, 56), (11, 89), (52, 365), (63, 444)]:
            with self.subTest(weeks=weeks, start=start):
                actual = weekday_quantiles(panel, start, weeks, backend)
                self.assertEqual(actual.shape, (len(panel) - start, panel.shape[1], 3))
                self.assertEqual(actual.dtype, np.float64)
                np.testing.assert_array_equal(actual, reference(panel, start, weeks))
        np.testing.assert_array_equal(panel, original)

    def test_numpy(self):
        self.check_against_definition("numpy")

    @unittest.skipUnless(seasonal._LIBRARY.is_file(), "optional native library absent")
    def test_native(self):
        self.check_against_definition("native")

    def test_auto_without_library(self):
        panel = np.arange(100, dtype=np.int64)[:, None]
        with patch.object(seasonal, "_LIBRARY", Path("/missing/floatline.so")):
            np.testing.assert_array_equal(weekday_quantiles(panel, 60), reference(panel, 60, 8))

    def test_first_effect_of_change_is_one_week_later(self):
        panel = np.full((90, 1), 10.0)
        original = weekday_quantiles(panel, 56)
        panel[64, 0] = 100.0
        changed = weekday_quantiles(panel, 56)
        np.testing.assert_array_equal(changed[:71 - 56], original[:71 - 56])
        self.assertGreater(changed[71 - 56, 0, 2], original[71 - 56, 0, 2])

    def test_invalid_arguments(self):
        panel = np.ones((100, 2))
        for start, weeks in [(55, 8), (100, 8), (20, 0), (-1, 2), (7, -1)]:
            with self.assertRaises(ValueError):
                weekday_quantiles(panel, start, weeks)
        for start, weeks in [(56.1, 8), (56, True), (False, 2)]:
            with self.assertRaises(TypeError):
                weekday_quantiles(panel, start, weeks)
        with self.assertRaises(ValueError):
            weekday_quantiles(panel, 56, backend="unknown")
        for invalid in [panel[:, 0], panel[:, :0], panel.astype(complex)]:
            with self.assertRaises(ValueError):
                weekday_quantiles(invalid, 56)
        for value in (np.inf, -np.inf, np.nan, -1):
            panel[90, 0] = value
            with self.assertRaises(ValueError):
                weekday_quantiles(panel, 56)
