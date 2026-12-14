"""Combine the historical study and two audited synthetic runs in one offline demo."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .data import NN5_SHA, SYNTHETIC_HASHES, TEHRAN_SHA
from .evaluation import CALIBRATION, TEST
from .pipeline import render, write_json


def _check_etl(report: dict, atms: int) -> None:
    """Verify the reference generator's counts, including both rows of each conflict."""
    n = {12: 1_545_932, 120: 15_310_001}[atms]
    counts = dict(accepted=n, duplicates=n // 101, invalid=n // 173, conflicts=2 * (n // 499))
    if (report["atms"] != atms or report["days"] != 730 or report["seed"] != 42
            or SYNTHETIC_HASHES.get(report["daily_sha256"]) != atms
            or report["audit"] != dict(counts, rows=sum(counts.values()))):
        raise ValueError(f"Unexpected provenance or audit counts for {atms} synthetic ATMs")


def _read_run(path: Path, report: dict | None = None, source: str = "tehran") -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if report is not None:
        source = "synthetic"
    if source == "tehran":
        digest = TEHRAN_SHA
        sites = ["ATM1", "ATM2", "ATM3"]
        first, days = date(2017, 3, 21), 1095
    elif source == "nn5":
        digest = NN5_SHA
        sites = [f"NN5-{i:03d}" for i in range(1, 112)]
        first, days = date(1996, 3, 18), 791
    else:
        digest = report["daily_sha256"]
        n = report["atms"]
        sites = [f"A{i:0{len(str(n))}d}" for i in range(1, n + 1)]
        first, days = date(2022, 1, 1), report["days"]

    dates = [(first + timedelta(days=i)).isoformat() for i in range(days - TEST, days)]
    expected = dict(source=source, sha256=digest, sites=sites, first=first.isoformat(),
                    last=dates[-1], test_start=dates[0], test_days=TEST,
                    test_site_days=TEST * len(sites), calibration_days=CALIBRATION,
                    training_days_including_lookback_and_validation=days - TEST - CALIBRATION)
    if data["dates"] != dates or any(data["summary"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"Replay dates, sites or provenance disagree with {source} input in {path}")

    def check(values, shape):
        x = np.asarray(values)
        if (x.shape != shape or x.dtype.kind not in "fiu" or not np.isfinite(x).all()
                or x.min() < 0 or (x.ndim == 3 and np.any(np.diff(x, axis=-1) < 0))):
            raise ValueError(f"Invalid replay values or dimensions in {path}, expected {shape}")

    check(data["actual"], (TEST, len(sites)))
    check(data["budget"], (TEST,))
    check(data["trailing"], (TEST, len(sites)))
    for key, width in (("models", 3), ("raw", 2)):
        if set(data[key]) != {"neural", "gbm", "weekday", "lag7"}:
            raise ValueError(f"Missing or unexpected {key} in {path}")
        for values in data[key].values():
            check(values, (TEST, len(sites), width))
    return data


def publish(build: Path, out: Path) -> None:
    """Validate all inputs before writing either combined artifact."""
    primary = _read_run(build / "tehran" / "replay.json")
    primary["benchmarks"] = []
    results = {"historical": primary["summary"]}
    nn5 = _read_run(build / "nn5" / "replay.json", source="nn5")
    nn5["observed_only"] = json.loads((build / "nn5" / "observed_only.json").read_text(encoding="utf-8"))
    primary["benchmarks"].append(nn5)
    results["nn5"] = dict(nn5["summary"], observed_only=nn5["observed_only"])
    for atms, suffix in ((12, ""), (120, "120")):
        path = build / f"scale{suffix}" / "report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        _check_etl(report, atms)
        run = _read_run(build / f"synthetic{suffix}" / "replay.json", report)
        primary["benchmarks"].append(dict(run, etl=report))
        results[f"synthetic{atms}"] = dict(run["summary"], etl=report)
    out.mkdir(parents=True, exist_ok=True)
    render(primary, out / "index.html")
    write_json(out / "results.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--out", type=Path, default=Path("demo"))
    args = parser.parse_args()
    publish(args.build, args.out)
    print(f"Combined report saved to {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
