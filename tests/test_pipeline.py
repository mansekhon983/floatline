import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch

from floatline.data import Panel, normalize, read_panel
from floatline.evaluation import CALIBRATION, TEST, calibrate, compare, metrics
from floatline.pipeline import backtest, forecast, render


class PanelTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "panel.csv"

    def test_source_normalization_keeps_zeros_and_drops_mean(self):
        raw = ("\ufeffDate,ATM 1,ATM 2,ATM 3,ATM (mean)\r\n"
               "2019-04-01 00:00:00,1.23,0,3.45,99999\r\n")
        self.path.write_bytes(normalize(raw.encode()))
        p = read_panel(self.path)
        self.assertEqual(p.sites, ["ATM1", "ATM2", "ATM3"])
        np.testing.assert_equal(p.values, [[1.23, 0, 3.45]])

    def test_reject_incomplete_or_malformed_tables(self):
        for extra in ["2024-02-29,A,2", "2024-03-02,A,3", "2024-03-01,B,4",
                      "2024-03-01,A,NaN", "2024-03-01,A,-1", "2024-03-01,b,4",
                      "2024-03-01,A,inf", "2024-02-30,A,5"]:
            with self.subTest(case=extra), self.assertRaises(ValueError):
                self.path.write_text("date,atm,amount\n2024-02-29,A,0\n" + extra + "\n")
                read_panel(self.path)

    def test_shard_order_and_headers_do_not_change_identity(self):
        header = "date,atm,amount\n"
        rows = ["2024-02-29,A,0\n", "2024-02-29,B,2\n"]
        for i, line in enumerate(reversed(rows)):
            (self.path.parent / f"part-{i}.csv").write_text(header + line)
        self.path.write_text(header + "".join(rows))
        self.assertEqual(read_panel(self.path).digest, read_panel(self.path.parent).digest)


class EvaluationTest(unittest.TestCase):
    def test_finite_sample_rank_and_no_lookahead(self):
        # window of nine uses eighth-smallest score, never today's label.
        y = np.arange(13, dtype=float)[:, None]
        q = np.zeros((len(y), 1, 3))
        bounds = calibrate(q, y, window=9)
        np.testing.assert_equal(bounds[:, 0, 2], [7, 8, 9, 10])
        updated = y.copy()
        updated[10:] = 1000
        other = calibrate(q, updated, window=9)
        np.testing.assert_equal(bounds[:2], other[:2])
        self.assertGreater(other[-1, 0, 2], bounds[-1, 0, 2])
        np.testing.assert_equal(calibrate(q, y[:-1], 9), bounds)

    def test_contraction_preserves_median_and_inclusive_bounds(self):
        raw = np.tile([1., 3., 27.], (10, 2, 1))
        y = np.full((10, 2), 3.)
        out = calibrate(raw, y, window=9)
        np.testing.assert_equal(out[0, 0], [3, 3, 25])
        self.assertEqual(metrics(y[-1:], out)["coverage"], 1.0)

    def test_wape_and_paired_bootstrap(self):
        y = np.tile([[0., 10.]], (14, 1))
        perfect = np.repeat(y[..., None], 3, axis=2)
        wrong = perfect + 1
        self.assertAlmostEqual(metrics(y, wrong)["wape"], 0.2)
        self.assertAlmostEqual(metrics(y, wrong)["interval_score"], 10)
        np.testing.assert_allclose(compare(y, perfect, wrong)["ci95"], [.2, .2])
        empty = np.zeros_like(y)
        self.assertIsNone(metrics(empty, wrong)["wape"])
        self.assertIsNone(compare(empty, perfect, wrong)["ci95"])


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = tempfile.TemporaryDirectory()
        cls.addClassCleanup(root.cleanup)
        cls.out = Path(root.name)
        count = 140 + CALIBRATION + TEST
        days = [date(2020, 1, 1) + timedelta(days=i) for i in range(count)]
        values = np.random.default_rng(0).uniform(0, 100, size=(count, 2))
        cls.panel = Panel(days, ["A", "B"], values, "test")
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        cls.summary, cls.data = backtest(cls.panel, cls.out)

    def test_portable_html_contains_full_precision_test_only(self):
        target = self.out / "index.html"
        render(self.data, target)
        text = target.read_text()
        self.assertNotIn("/*DATA*/", text)
        payload = json.loads(text.split('id="run" type="application/json">')[1].split("</script>")[0])
        self.assertEqual(len(payload["dates"]), TEST)
        self.assertEqual(payload["models"]["lag7"][-1][0][1], self.panel.values[-8, 0])

    def test_budget_does_not_see_its_target(self):
        for i in range(TEST):
            t = len(self.panel.days) - TEST + i
            self.assertAlmostEqual(self.data["budget"][i],
                                   self.panel.values[t-28:t].sum(axis=1).mean())

    def test_checkpoint_as_of_test_date(self):
        for j in [0, 17, TEST - 1]:
            p = self.panel
            cut = len(p.days) - TEST + j
            history = Panel(p.days[:cut], p.sites, p.values[:cut], "partial")
            response = forecast(history, self.out)
            self.assertEqual(self.data["dates"][j], response["date"])
            q = [[r[k] for k in ["lower", "median", "upper"]] for r in response["forecasts"]]
            np.testing.assert_allclose(q, self.data["models"]["neural"][j], rtol=1e-5, atol=1e-4)

    def test_forecast_rejects_unseen_sites_and_training_overlap(self):
        p = self.panel
        with self.assertRaisesRegex(ValueError, "ATM identities"):
            forecast(Panel(p.days, ["A", "X"], p.values, "partial"), self.out)
        with self.assertRaisesRegex(ValueError, "post-training"):
            forecast(Panel(p.days[:200], p.sites, p.values[:200], "partial"), self.out)
