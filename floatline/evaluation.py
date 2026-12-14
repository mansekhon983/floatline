"""Walk-forward calibration and paired, time-aware evaluation."""

import math

import numpy as np

CALIBRATION = 112
TEST = 182
ALPHA = 0.20


def calibrate(raw: np.ndarray, actual: np.ndarray, window: int = CALIBRATION) -> np.ndarray:
    """Use only the previous window of realized errors per site.

    The final forecast may have no label. Signed nonconformity scores allow
    contraction. Neither endpoint is allowed to cross the unchanged median.
    """
    if raw.shape != (len(raw), actual.shape[1], 3) or len(raw) - len(actual) not in (0, 1):
        raise ValueError("Expected matching forecasts and observations, optionally plus tomorrow")
    k = math.ceil((window + 1) * (1 - ALPHA))
    if not 1 <= k <= window < len(raw):
        raise ValueError("Insufficient calibration history")
    past = raw[:-1]
    y = actual[:len(past)]
    score = np.maximum(past[..., 0] - y, y - past[..., 2])
    history = np.lib.stride_tricks.sliding_window_view(score, window, axis=0)
    correction = np.partition(history, k - 1, axis=-1)[..., k - 1]
    low, mid, high = raw[window:].transpose(2, 0, 1)
    return np.stack((np.clip(low - correction, 0, mid), mid,
                     np.maximum(high + correction, mid)), axis=-1)


def metrics(y, q):
    """Pool site-days. Zero withdrawal days contribute to all numerators."""
    low, mid, high = np.moveaxis(q, -1, 0)
    err = np.abs(mid - y)
    width = high - low
    outside = np.maximum(low - y, 0) + np.maximum(y - high, 0)
    return {
        "mae": float(err.mean()),
        "wape": float(err.sum() / y.sum()) if y.sum() else None,
        "coverage": float(((low <= y) & (y <= high)).mean()),
        "width": float(width.mean()),
        "interval_score": float((width + 2 / ALPHA * outside).mean()),
    }


def compare(y, model, baseline, block=7, samples=2000):
    """Paired moving-block bootstrap, preserving contemporaneous ATM shocks.

    Positive values mean the model has smaller absolute error. Each bootstrap
    sample resamples entire consecutive runs of days, all sites together.
    """
    diff = (np.abs(y - baseline[..., 1]) - np.abs(y - model[..., 1])).sum(axis=1)
    totals = y.sum(axis=1)
    if not totals.sum():
        return {"wape_gain": None, "ci95": None}
    rng = np.random.default_rng(42)
    starts = rng.integers(len(y) - block + 1, size=(samples, math.ceil(len(y) / block)))
    idx = (starts[..., None] + np.arange(block)).reshape(samples, -1)[:, :len(y)]
    den = totals[idx].sum(1)
    gain = diff[idx].sum(1)[den > 0] / den[den > 0]
    return {"wape_gain": float(diff.sum() / totals.sum()),
            "ci95": np.quantile(gain, [0.025, 0.975]).tolist() if len(gain) else None}


def evaluate(y, raw):
    """raw maps model IDs to quantile arrays including calibration days."""
    truth = y[CALIBRATION:]
    bands = {name: calibrate(q, y) for name, q in raw.items()}
    report = {}
    for name, q in bands.items():
        report[name] = {
            "raw": metrics(truth, raw[name][CALIBRATION:]),
            "adjusted": metrics(truth, q),
            "last_28_days": metrics(truth[-28:], q[-28:]),
            "by_site": [metrics(truth[:, j], q[:, j]) for j in range(truth.shape[1])],
        }
    comparisons = {name: compare(truth, bands["neural"], bands[name])
                   for name in bands if name != "neural"}
    return bands, report, comparisons
