"""Shared, one-day-ahead residual quantile network for daily ATM panels."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LOOKBACK = 56
QUANTILES = (0.1, 0.5, 0.9)


def _validate(values: np.ndarray, dates: list[date]) -> np.ndarray:
    values = np.asarray(values)
    if (values.ndim != 2 or not values.shape[1] or len(values) != len(dates)
            or values.dtype.kind not in "fiu"):
        raise ValueError("Expected a numeric [day, ATM] panel with one date per day")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Demand must be finite and nonnegative")
    if any(b - a != timedelta(days=1) for a, b in zip(dates, dates[1:])):
        raise ValueError("Dates must be consecutive and increasing")
    return values.astype(np.float64, copy=False)


def _windows(prior: np.ndarray, days: list[date]):
    """At target day t the last column of history is yesterday's withdrawal."""
    history = np.lib.stride_tricks.sliding_window_view(prior, LOOKBACK, axis=0)
    scale = np.maximum(history[..., -28:].mean(-1), 0.5 * history.mean(-1))
    # Bound extreme lag ratios following a prolonged outage. A completely
    # inactive history falls back to a zero forecast outside the network.
    x = np.minimum(history / np.where(scale > 0, scale, 1)[..., None], 8)
    weekly = x[..., ::7]  # t-56, t-49, ..., t-7
    anchor = np.median(weekly, axis=-1)
    yesterday = x[..., -1] - np.median(x[..., 6:-1:7], axis=-1)
    network = np.broadcast_to(yesterday.mean(1, keepdims=True), scale.shape)
    features = [
        anchor,
        np.median(weekly[..., -4:], axis=-1),
        weekly.mean(-1),
        weekly.std(-1),
        yesterday,
        network,
        (x == 0).mean(-1),
        x.std(-1),
        *(x[..., -lag] for lag in (1, 2, 3, 7, 14, 21, 28)),
        *(x[..., -width:].mean(-1) for width in (3, 7, 14, 56)),
    ]
    # The target date is known at forecast time, including its weekday.
    weekday = np.eye(7)[[d.weekday() for d in days]]
    month_phase = 2 * np.pi * np.array([d.day - 1 for d in days]) / 31
    calendar = np.column_stack((weekday, np.sin(month_phase), np.cos(month_phase)))
    features.extend(np.broadcast_to(col[:, None], scale.shape) for col in calendar.T)
    return torch.from_numpy(np.stack(features, axis=-1).astype(np.float32)), scale


class _ResidualMLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, 32), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 3),
        )
        # Start with an unmodified same-weekday median and ~0.4-unit gaps.
        nn.init.zeros_(self.layers[-1].weight)
        with torch.no_grad():
            self.layers[-1].bias.copy_(torch.tensor([0.0, -0.7, -0.7]))

    def forward(self, x):
        adjustment, left, right = self.layers(x).unbind(-1)
        center = x[..., 0] + adjustment
        return torch.stack((center - F.softplus(left), center, center + F.softplus(right)), -1)


def _fit(x, y, split):
    model = _ResidualMLP(x.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.02)
    levels = torch.tensor(QUANTILES)

    def pinball(pred, truth):
        error = truth.unsqueeze(-1) - pred
        return torch.maximum(levels * error, (levels - 1) * error).mean()

    best_loss = float("inf")
    for epoch in range(1, 81):
        model.train()
        for idx in torch.randperm(split).split(256):
            loss = pinball(model(x[idx]), y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = pinball(model(x[split:]).clamp_min(0), y[split:]).item()
        if not np.isfinite(val):
            raise ValueError("Non-finite validation loss, check input scales")
        if val < best_loss:
            best_loss, best_epoch = val, epoch
            best_state = {key: tensor.clone() for key, tensor in model.state_dict().items()}
        if epoch - best_epoch >= 10:
            break
    model.load_state_dict(best_state)
    return model, {
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "validation_pinball": best_loss,
    }


@torch.inference_mode()
def _predict(model, x, scales):
    return model(x).clamp_min(0).numpy() * scales[..., None]


def fit_predict(
    values: np.ndarray, dates: list[date], train_end: int, seed: int = 42,
    *, checkpoint: Path | None = None,
) -> tuple[np.ndarray, dict]:
    """Fit on days < train_end and forecast each later day from observed history.

    values has shape [day, ATM]. Returns ordered P10, P50, P90 predictions in
    original units, shape [days after split, ATM, 3], plus training diagnostics.
    """
    values = _validate(values, dates)
    if not isinstance(train_end, (int, np.integer)):
        raise TypeError("train_end must be an integer")
    train_end = int(train_end)
    if not LOOKBACK + 14 <= train_end < len(values):
        raise ValueError("Need at least 70 training days and one forecast day")

    x, scales = _windows(values[:-1], dates[LOOKBACK:])
    n_sites = values.shape[1]
    prefix = train_end - LOOKBACK
    val_days = min(84, max(7, prefix // 5))
    train_days = prefix - val_days
    # Targets stop at the training boundary. No labels from the forecast
    # period enter model selection, normalization or gradient updates.
    y = np.divide(values[LOOKBACK:train_end], scales[:prefix],
                  out=np.zeros_like(scales[:prefix]), where=scales[:prefix] > 0)
    y = torch.from_numpy(y.astype(np.float32)).flatten()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model, info = _fit(x[:prefix].flatten(0, 1), y, train_days * n_sites)
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format": 1, "n_sites": n_sites, "state_dict": model.state_dict()}, checkpoint)
    info.update(
        seed=seed,
        lookback=LOOKBACK,
        train_days=train_days,
        validation_days=val_days,
        train_examples=train_days * n_sites,
        validation_examples=val_days * n_sites,
    )
    return _predict(model, x[prefix:], scales[prefix:]), info


def predict_next(
    checkpoint: Path, values: np.ndarray, dates: list[date], *, days: int = 1
) -> np.ndarray:
    """Predict tomorrow, optionally preceded by days - 1 historical forecasts.

    Supply observations through today in training site order. Returns [ATM, 3]
    for a single day, [days, ATM, 3] for a rolling window ending tomorrow.
    """
    values = _validate(values, dates)
    if not isinstance(days, (int, np.integer)) or isinstance(days, bool):
        raise TypeError("days must be an integer")
    days = int(days)
    if days < 1 or len(values) < LOOKBACK + days - 1:
        raise ValueError("Need a positive horizon and 56 prior days per prediction")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["format"] != 1 or saved["n_sites"] != values.shape[1]:
        raise ValueError("Checkpoint version or ATM count mismatch")
    targets = list(dates[len(dates) - days + 1:]) + [dates[-1] + timedelta(days=1)]
    x, scales = _windows(values[-(LOOKBACK + days - 1):], targets)
    with torch.random.fork_rng(devices=[]):
        model = _ResidualMLP(x.shape[-1])
        model.load_state_dict(saved["state_dict"])
    result = _predict(model.eval(), x, scales)
    return result[0] if days == 1 else result
