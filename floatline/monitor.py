"""Post-deployment checks: a bias alarm on matured outcomes and input importance."""

from datetime import date

import numpy as np
import torch

from .evaluation import CALIBRATION
from .neural import _ResidualMLP, _windows, LOOKBACK

# Standard CUSUM settings for a standardized statistic: detect a one-sigma
# sustained shift; in-control average run length is several hundred days.
K, H = 0.5, 5.0


def bias_alarm(actual: np.ndarray, median: np.ndarray, dates: list[date]) -> dict:
    """Two-sided CUSUM on the network-wide signed relative error of the median.

    actual and median cover calibration then test days, shape [days, ATMs].
    The reference mean and spread come only from the first CALIBRATION days,
    and each day's statistic uses that day's outcome after it is observed.
    """
    total = median.sum(axis=1)
    error = np.divide(actual.sum(axis=1) - total, total, out=np.zeros_like(total), where=total > 0)
    ref = error[:CALIBRATION]
    mu, sigma = float(ref.mean()), float(ref.std(ddof=1))
    z = (error - mu) / (sigma if sigma > 0 else 1.0)
    high = low = 0.0
    alarms = []
    for t, value in enumerate(z):
        high, low = max(0.0, high + value - K), max(0.0, low - value - K)
        if high > H or low > H:
            # Positive error means demand ran above the forecast.
            alarms.append({"date": dates[t].isoformat(), "period": "calibration" if t < CALIBRATION else "test",
                           "direction": "under-forecast" if high > H else "over-forecast"})
            high = low = 0.0
    return {"k": K, "h": H, "reference_mean": mu, "reference_sd": sigma, "alarms": alarms}


GROUPS = {
    "Same-weekday medians, mean and spread": [0, 1, 2, 3],
    "Yesterday's surprise (own and network)": [4, 5],
    "Zero share and overall volatility": [6, 7],
    "Lags 1-28 days": list(range(8, 15)),
    "Trailing means 3-56 days": list(range(15, 19)),
    "Calendar (weekday, day of month)": list(range(19, 28)),
}


@torch.inference_mode()
def permutation_importance(checkpoint, values: np.ndarray, dates: list[date],
                           first: int, repeats: int = 10, seed: int = 0) -> list[dict]:
    """WAPE increase on days [first, end) when one input group is shuffled across ATM-days.

    Shuffling a group keeps its columns together, so correlated inputs within a
    group are not credited separately. Larger means the network leans on it more.
    """
    x, scale = _windows(values[:-1], dates[LOOKBACK:])
    x, scale = x[first - LOOKBACK:], scale[first - LOOKBACK:]
    y = values[first:]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = _ResidualMLP(x.shape[-1])
    model.load_state_dict(saved["state_dict"])
    model.eval()

    def wape(features):
        mid = model(features)[..., 1].clamp_min(0).numpy() * scale
        return float(np.abs(mid - y).sum() / y.sum())

    base = wape(x)
    flat = x.reshape(-1, x.shape[-1])
    rng = np.random.default_rng(seed)
    out = []
    for name, cols in GROUPS.items():
        scores = []
        for _ in range(repeats):
            shuffled = flat.clone()
            shuffled[:, cols] = flat[rng.permutation(len(flat))][:, cols]
            scores.append(wape(shuffled.reshape(x.shape)) - base)
        out.append({"group": name, "inputs": len(cols), "wape_increase": float(np.mean(scores)),
                    "sd": float(np.std(scores))})
    return sorted(out, key=lambda r: -r["wape_increase"])
