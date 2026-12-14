"""End-to-end experiment and saved-model inference."""

import hashlib
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import sklearn
import torch

from . import gbm
from .data import Panel
from .monitor import bias_alarm, permutation_importance
from .evaluation import CALIBRATION, TEST, calibrate, evaluate
from .neural import fit_predict, predict_next
from .seasonal import weekday_quantiles

WEB = Path(__file__).resolve().parents[1] / "web"


def backtest(panel: Panel, out: Path) -> tuple[dict, dict]:
    days, sites, values = panel.days, panel.sites, panel.values
    start = len(values) - TEST - CALIBRATION
    if start < 140:
        raise ValueError(f"Need at least {TEST + CALIBRATION + 140} days")
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "weights.pt"
    model, fit = fit_predict(values, days, start, checkpoint=checkpoint)
    boosted, boosted_fit = gbm.fit_predict(values, days, start)
    raw = {
        "neural": model,
        "gbm": boosted,
        "weekday": weekday_quantiles(values, start),
        "lag7": np.repeat(values[start - 7:-7, :, None], 3, axis=2),
    }
    bands, scores, gains = evaluate(values[start:], raw)
    monitor = bias_alarm(values[start:], model[..., 1], days[start:])
    importance = permutation_importance(checkpoint, values, days, len(values) - TEST)
    summary = {
        "source": panel.source, "sha256": panel.digest, "sites": sites,
        "first": days[0].isoformat(), "last": days[-1].isoformat(),
        "training_days_including_lookback_and_validation": start,
        "validation_start": days[start - fit["validation_days"]].isoformat(),
        "calibration_start": days[start].isoformat(), "calibration_days": CALIBRATION,
        "test_start": days[-TEST].isoformat(), "test_days": TEST,
        "test_site_days": TEST * len(sites), "zero_observations": int((values == 0).sum()),
        "fit": fit, "gbm_fit": boosted_fit, "scores": scores, "neural_vs": gains,
        "monitor": monitor, "importance": importance,
        "versions": {"numpy": np.__version__, "torch": str(torch.__version__),
                     "scikit-learn": sklearn.__version__},
    }
    # Separate the portable report from the local weights and the training contract.
    contract = {
        "sites": sites, "trained_through": days[start - 1].isoformat(),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    write_json(out / "contract.json", contract)
    write_json(out / "results.json", summary)
    # A shared cash ceiling must be known before seeing the day's withdrawals.
    totals = values[-TEST - 28:-1].sum(axis=1)
    cap = np.lib.stride_tricks.sliding_window_view(totals, 28).mean(axis=1)
    # Rule-of-thumb incumbent: each ATM's mean over the 28 days before the target day.
    trailing = np.lib.stride_tricks.sliding_window_view(
        values[-TEST - 28:-1], 28, axis=0).mean(axis=-1)
    # One date-major array per model. The UI can recompute all slices offline.
    data = {
        "summary": summary,
        "dates": [d.isoformat() for d in days[-TEST:]],
        "actual": values[-TEST:].tolist(),
        "budget": cap.tolist(),
        "trailing": trailing.tolist(),
        "models": {k: v.tolist() for k, v in bands.items()},
        "raw": {k: v[-TEST:, :, ::2].tolist() for k, v in raw.items()},
    }
    return summary, data


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def render(data: dict, path: Path) -> None:
    def read(name):
        return (WEB / name).read_text(encoding="utf-8")

    page = read("index.html").replace("/*STYLE*/", read("style.css"))
    page = page.replace("/*APP*/", read("app.js"))
    blob = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page.replace("/*DATA*/", blob), encoding="utf-8")


def forecast(panel: Panel, out: Path) -> dict:
    contract = json.loads((out / "contract.json").read_text())
    checkpoint = out / "weights.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != contract["checkpoint_sha256"]:
        raise ValueError("Checkpoint and run metadata do not match")
    if panel.sites != contract["sites"]:
        raise ValueError("ATM identities differ from the training run")
    if len(panel.days) < 56 + CALIBRATION or (
        panel.days[-CALIBRATION].isoformat() <= contract["trained_through"]
    ):
        raise ValueError("Need 56 history days plus 112 post-training days for calibration")
    raw = predict_next(checkpoint, panel.values, panel.days, days=CALIBRATION + 1)
    tomorrow = calibrate(raw, panel.values[-CALIBRATION:])[0]
    return {
        "date": (panel.days[-1] + timedelta(days=1)).isoformat(),
        "trained_through": contract["trained_through"],
        "forecasts": [
            dict(atm=site, lower=float(lo), median=float(mid), upper=float(hi))
            for site, (lo, mid, hi) in zip(panel.sites, tomorrow)
        ],
    }
