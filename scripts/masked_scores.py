"""Rescore a saved run, excluding ATM-days that were filled rather than observed."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

run, mask_path = Path(sys.argv[1]), Path(sys.argv[2])
data = json.loads((run / "replay.json").read_text(encoding="utf-8"))
sites, dates = data["summary"]["sites"], data["dates"]
filled = {(r["date"], r["atm"]) for r in csv.DictReader(mask_path.open())}
keep = np.array([[(d, s) not in filled for s in sites] for d in dates])
y = np.asarray(data["actual"])
report = {"excluded_site_days": int((~keep).sum()), "scored_site_days": int(keep.sum()), "models": {}}
for name, bands in data["models"].items():
    q = np.asarray(bands)
    err = np.abs(q[..., 1] - y)[keep]
    inside = ((q[..., 0] <= y) & (y <= q[..., 2]))[keep]
    report["models"][name] = {"wape": float(err.sum() / y[keep].sum()), "coverage": float(inside.mean())}
(run / "observed_only.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
for name, r in report["models"].items():
    print(f"{name:8} observed-only WAPE {r['wape']:.2%}  coverage {r['coverage']:.2%}")
print(f"excluded {report['excluded_site_days']} filled test ATM-days of {y.size}")
