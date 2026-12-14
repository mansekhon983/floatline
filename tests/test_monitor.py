"""The bias alarm is quiet in control, fires after a sustained shift, and never looks ahead."""
from datetime import date, timedelta
from pathlib import Path
import tempfile
import unittest

import numpy as np

from floatline.evaluation import CALIBRATION
from floatline.monitor import GROUPS, bias_alarm, permutation_importance
from floatline.neural import fit_predict


class MonitorTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.n = CALIBRATION + 120
        self.dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(self.n)]
        self.median = np.full((self.n, 4), 100.0)
        self.actual = self.median * (1 + rng.normal(0, 0.05, (self.n, 1)))

    def test_fires_only_after_the_shift(self):
        shifted = self.actual.copy()
        shifted[CALIBRATION + 60:] *= 0.7  # demand drops by 30%
        alarms = bias_alarm(shifted, self.median, self.dates)["alarms"]
        first = date.fromisoformat(alarms[0]["date"])
        self.assertGreaterEqual(first, self.dates[CALIBRATION + 60])
        self.assertLess(first, self.dates[CALIBRATION + 70])
        self.assertEqual(alarms[0]["direction"], "over-forecast")

    def test_future_outcomes_do_not_change_earlier_alarms(self):
        base = bias_alarm(self.actual, self.median, self.dates)["alarms"]
        changed = self.actual.copy()
        changed[-10:] *= 5
        late = bias_alarm(changed, self.median, self.dates)["alarms"]
        cutoff = self.dates[-10].isoformat()
        self.assertEqual([a for a in base if a["date"] < cutoff], [a for a in late if a["date"] < cutoff])

    def test_importance_covers_every_input_once(self):
        cols = sorted(c for group in GROUPS.values() for c in group)
        self.assertEqual(cols, list(range(28)))
        rng = np.random.default_rng(15)
        values = rng.poisson(rng.uniform(0.35, 1.6, (7, 2))[np.arange(164) % 7] * [100, 7000])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.pt"
            fit_predict(values, self.dates[:164], 140, checkpoint=path)
            rows = permutation_importance(path, values, self.dates[:164], 140, repeats=2)
        self.assertEqual({r["group"] for r in rows}, set(GROUPS))
        self.assertTrue(all(np.isfinite(r["wape_increase"]) for r in rows))


if __name__ == "__main__":
    unittest.main()
