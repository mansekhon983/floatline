import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from floatline.data import NN5_SHA, SYNTHETIC_HASHES, TEHRAN_SHA
from floatline.evaluation import CALIBRATION, TEST
from floatline.portfolio import publish


def replay(sites, source, digest, first, last):
    n = len(sites)
    test = [str(last - timedelta(days=i)) for i in reversed(range(TEST))]
    summary = dict(source=source, sha256=digest, sites=sites, first=str(first),
                   last=str(last), test_start=test[0], test_days=TEST, test_site_days=TEST * n,
                   training_days_including_lookback_and_validation=(last - first).days + 1 - TEST - CALIBRATION,
                   calibration_days=CALIBRATION)
    names = ("neural", "gbm", "weekday", "lag7")
    return dict(summary=summary, dates=test, actual=[[2] * n] * TEST, budget=[n] * TEST, trailing=[[2] * n] * TEST,
                models={key: [[[1, 2, 3]] * n] * TEST for key in names},
                raw={key: [[[1, 3]] * n] * TEST for key in names})


class PortfolioTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.build = Path(tmp.name)
        self.out = self.build / "nested" / "report"
        self.historical = replay(["ATM1", "ATM2", "ATM3"], "tehran", TEHRAN_SHA,
                                 date(2017, 3, 21), date(2020, 3, 19))
        self.save("tehran/replay.json", self.historical)
        self.nn5 = replay([f"NN5-{i:03d}" for i in range(1, 112)], "nn5", NN5_SHA,
                          date(1996, 3, 18), date(1998, 5, 17))
        self.save("nn5/replay.json", self.nn5)
        self.observed = {"excluded_site_days": 1, "scored_site_days": 2, "models": {}}
        self.save("nn5/observed_only.json", self.observed)
        self.reports = []
        for n, suffix, audit in [(12, "", [1576370, 1545932, 8936, 15306, 6196]),
                                 (120, "120", [15611444, 15310001, 88497, 151584, 61362])]:
            sha = next(h for h, size in SYNTHETIC_HASHES.items() if size == n)
            counts = dict(zip(["rows", "accepted", "invalid", "duplicates", "conflicts"], audit))
            report = dict(atms=n, days=730, seed=42, daily_sha256=sha, audit=counts, etl_seconds=0.5)
            self.reports.append(report)
            self.save(f"scale{suffix}/report.json", report)
            sites = ["A" + str(i + 1).zfill(len(str(n))) for i in range(n)]
            run = replay(sites, "synthetic", sha, date(2022, 1, 1), date(2023, 12, 31))
            self.save(f"synthetic{suffix}/replay.json", run)

    def save(self, name, obj):
        path = self.build / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(obj))

    def test_publish_keeps_studies_and_audits_separate(self):
        publish(self.build, self.out)
        html = (self.out / "index.html").read_text()
        data = json.loads(html.split('id="run" type="application/json">')[1].split("</script>")[0])
        results = json.loads((self.out / "results.json").read_text())
        studies = data.pop("benchmarks")
        self.assertEqual(data, self.historical)
        real = studies.pop(0)
        self.assertEqual(real, dict(self.nn5, observed_only=self.observed))
        self.assertEqual(results["nn5"], dict(self.nn5["summary"], observed_only=self.observed))
        self.assertEqual(results["historical"], self.historical["summary"])
        self.assertEqual([study["etl"] for study in studies], self.reports)
        for study, key in zip(studies, ["synthetic12", "synthetic120"]):
            self.assertNotIn("etl", study["summary"])
            self.assertEqual(results[key], dict(study["summary"], etl=study["etl"]))

    def test_swapped_digest_or_conflicting_counts_block_publish(self):
        report, other = self.reports
        for change in [dict(daily_sha256=other["daily_sha256"]), dict(days=731),
                       dict(audit=dict(report["audit"], accepted=0))]:
            self.save("scale/report.json", dict(report, **change))
            with self.assertRaisesRegex(ValueError, "audit"):
                publish(self.build, self.out)
            self.assertFalse(self.out.exists())

    def test_reject_changed_identity_dates_and_shape(self):
        data = self.historical
        for change in [dict(summary=dict(data["summary"], sites=["ATM2", "ATM1", "ATM3"])),
                       dict(summary=dict(data["summary"], sha256="unknown")),
                       dict(dates=data["dates"][::-1]), dict(actual=data["actual"][:-1]),
                       dict(models=dict(data["models"], neural=data["raw"]["neural"]))]:
            self.save("tehran/replay.json", dict(data, **change))
            with self.assertRaises(ValueError):
                publish(self.build, self.out)
