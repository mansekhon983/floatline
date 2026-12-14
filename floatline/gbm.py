"""Gradient-boosted quantile baseline on exactly the network's inputs and splits.

The network and this model see the same 28 normalized features, the same
training days and the same time-ordered validation window. Any accuracy gap is
therefore due to the learner, not to extra information.
"""

from datetime import date

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .neural import LOOKBACK, QUANTILES, _validate, _windows

MAX_ROUNDS = 400


def _pinball(q: float, pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    error = truth - pred
    return np.maximum(q * error, (q - 1) * error)


def fit_predict(
    values: np.ndarray, dates: list[date], train_end: int, seed: int = 42
) -> tuple[np.ndarray, dict]:
    """Fit one booster per quantile on days < train_end; forecast every later day.

    Returns ordered P10, P50, P90 in original units, shape [days after split, ATM, 3].
    """
    values = _validate(values, dates)
    train_end = int(train_end)
    if not LOOKBACK + 14 <= train_end < len(values):
        raise ValueError("Need at least 70 training days and one forecast day")

    x, scales = _windows(values[:-1], dates[LOOKBACK:])
    x, n_sites = x.numpy().astype(np.float64), values.shape[1]
    prefix = train_end - LOOKBACK
    val_days = min(84, max(7, prefix // 5))
    split = (prefix - val_days) * n_sites
    y = np.divide(values[LOOKBACK:train_end], scales[:prefix],
                  out=np.zeros_like(scales[:prefix]), where=scales[:prefix] > 0).ravel()
    flat = x.reshape(-1, x.shape[-1])
    train_x, val_x, future_x = flat[:split], flat[split:prefix * n_sites], flat[prefix * n_sites:]

    preds, rounds = [], []
    for q in QUANTILES:
        # No internal random hold-out: the round count is chosen on the same
        # time-ordered validation window the network uses for its checkpoint.
        booster = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=MAX_ROUNDS, learning_rate=0.05,
            max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
            early_stopping=False, random_state=seed,
        ).fit(train_x, y[:split])
        losses = [_pinball(q, np.maximum(p, 0), y[split:]).mean()
                  for p in booster.staged_predict(val_x)]
        best = int(np.argmin(losses))
        rounds.append(best + 1)
        preds.append(next(p for i, p in enumerate(booster.staged_predict(future_x)) if i == best))

    out = np.sort(np.stack(preds, -1).clip(min=0), axis=-1)  # enforce P10 <= P50 <= P90
    out = out.reshape(len(values) - train_end, n_sites, 3) * scales[prefix:, :, None]
    return out, {"rounds": dict(zip(("p10", "p50", "p90"), rounds)),
                 "train_examples": split, "validation_examples": val_days * n_sites}
