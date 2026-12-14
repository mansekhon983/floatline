"""No external datasets, accelerators or network required."""

import json
from datetime import date, timedelta
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from floatline.neural import LOOKBACK, fit_predict, predict_next


class NeuralForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dates = [date(2023, 11, 20) + timedelta(days=i) for i in range(164)]
        rng = np.random.default_rng(15)
        weekly = rng.uniform(0.35, 1.6, (7, 3))
        cls.values = rng.poisson(weekly[np.arange(164) % 7] * [100, 7000, 0])
        cls.cut = 140
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.path = Path(directory.name) / "weights" / "network.pt"
        cls.q, cls.meta = fit_predict(cls.values, cls.dates, cls.cut, checkpoint=cls.path)

    def test_order_shape_and_training_boundaries(self):
        self.assertEqual(self.q.shape, (24, 3, 3))
        self.assertTrue(np.isfinite(self.q).all())
        self.assertTrue((self.q >= 0).all())
        self.assertTrue((np.diff(self.q, axis=-1) >= 0).all())
        np.testing.assert_array_equal(self.q[:, 2], 0)
        info = self.meta
        json.dumps(info, allow_nan=False)
        self.assertEqual(LOOKBACK + info["train_days"] + info["validation_days"], self.cut)
        self.assertEqual(info["train_examples"], 3 * info["train_days"])
        self.assertGreater(info["parameter_count"], 0)
        self.assertTrue(1 <= info["best_epoch"] <= info["epochs_run"])

    def test_reproducible_without_shifting_caller_rng(self):
        before = torch.get_rng_state()
        q, info = fit_predict(self.values, self.dates, self.cut)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(info, self.meta)
        np.testing.assert_array_equal(q, self.q)

    def test_rescaling_one_atm_leaves_other_sites_unchanged(self):
        factor = np.array([1, 1024, 1])
        q, info = fit_predict(self.values * factor, self.dates, self.cut)
        self.assertEqual(info, self.meta)
        np.testing.assert_array_equal(q, self.q * factor[:, None])

    def test_shortest_all_zero_panel(self):
        q, info = fit_predict(np.zeros((71, 1)), self.dates[:71], 70)
        self.assertEqual((info["train_days"], info["validation_days"]), (7, 7))
        self.assertEqual(q.shape, (1, 1, 3))
        np.testing.assert_array_equal(q, 0)

    def test_changing_outcomes_cannot_affect_earlier_or_same_day(self):
        changed = self.values.copy()
        changed[self.cut + 4:] = 99_000_000
        q, info = fit_predict(changed, self.dates, self.cut)
        self.assertEqual(self.meta, info)
        np.testing.assert_array_equal(q[:5], self.q[:5])
        self.assertFalse(np.array_equal(q[5:], self.q[5:]))

    def test_checkpoint_matches_batch_including_rolling_calibration(self):
        v, d, cut = self.values, self.dates, self.cut
        for t in (cut, cut + 3, len(v) - 1):
            # The single prediction only needs the 56 days before its target.
            one = predict_next(self.path, v[t-LOOKBACK:t], d[t-LOOKBACK:t])
            self.assertEqual(one.shape, (3, 3))
            np.testing.assert_allclose(one, self.q[t - cut], rtol=1e-5, atol=1e-4)
        rolling = predict_next(self.path, v[:-1], d[:-1], days=len(v) - cut)
        np.testing.assert_allclose(rolling, self.q, rtol=1e-5, atol=1e-4)

        # Extending a historical batch with a bad reading must leave all
        # forecasts through the bad reading's own date unchanged.
        extended = np.vstack((v, [1e10, 1e10, 1e10]))
        dates = d + [d[-1] + timedelta(days=1)]
        longer = predict_next(self.path, extended, dates, days=len(v) - cut + 2)
        np.testing.assert_allclose(longer[:-2], self.q, rtol=1e-5, atol=1e-4)
        before_bad = predict_next(self.path, v, d)
        np.testing.assert_allclose(longer[-2], before_bad, rtol=1e-5, atol=1e-4)

    def test_bad_panel_and_checkpoint_requests(self):
        v, d = self.values, self.dates
        for bad in (-1, np.inf, np.nan):
            invalid = v.astype(float)
            invalid[10, 1] = bad
            with self.assertRaises(ValueError):
                fit_predict(invalid, d, self.cut)
        for panel, dates, train_end in (
            (v, d, 69), (v, d, len(v)), (v[:-1], d, self.cut),
            (v[:, :0], d, self.cut), (v, d[::-1], self.cut),
        ):
            with self.assertRaises(ValueError):
                fit_predict(panel, dates, train_end)
        with self.assertRaises(ValueError):
            predict_next(self.path, v[:, :1], d)
        for days in (0, len(v) - LOOKBACK + 2):
            with self.assertRaises(ValueError):
                predict_next(self.path, v, d, days=days)
