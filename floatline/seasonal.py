"""Rolling empirical forecasts from the last W matching weekdays."""

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

_LIBRARY = Path(__file__).resolve().parents[1] / "native" / "libseasonal.so"


@lru_cache(maxsize=1)
def _load_kernel():
    if not _LIBRARY.is_file():
        raise FileNotFoundError(f"Build {_LIBRARY.name} first (see docs/native.md)")
    kernel = ctypes.CDLL(str(_LIBRARY)).weekday_quantiles
    kernel.argtypes = [
        np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS, ALIGNED"),
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        np.ctypeslib.ndpointer(np.float64, ndim=3, flags="C_CONTIGUOUS, ALIGNED, WRITEABLE"),
    ]
    kernel.restype = ctypes.c_int
    return kernel


def _numpy(values, start, weeks, out):
    # A view over histories [t - 7W, t). Keep every seventh element.
    history = np.lib.stride_tricks.sliding_window_view(
        values[start - 7 * weeks : -1], 7 * weeks, axis=0
    )[..., ::7]
    # Bound the sorted copy to ~4 MiB or one day, whichever is larger.
    batch = max(1, (4 << 20) // (weeks * values.shape[1] * values.itemsize))
    for i in range(0, len(out), batch):
        x = history[i : i + batch].copy(order="C")
        x.sort(axis=-1)
        for k, p in enumerate((0.1, 0.5, 0.9)):
            rank = (weeks - 1) * p
            lo = int(rank)
            f = rank - lo
            a, b = x[..., lo], x[..., min(lo + 1, weeks - 1)]
            # Use the nearer endpoint, matching NumPy's linear interpolation.
            out[i : i + batch, :, k] = (
                a + (b - a) * f if f < 0.5 else b - (b - a) * (1.0 - f)
            )


def weekday_quantiles(
    values: np.ndarray, start: int, weeks: int = 8, backend: str = "auto"
) -> np.ndarray:
    """Return P10/P50/P90 for days [start, T) in a complete daily panel [T, N].

    At day t, only values at t-7, t-14, ..., t-7*weeks enter the forecast.
    Select 'native' to require the compiled kernel, 'numpy' to force NumPy, or
    'auto' to use the kernel if built. The output shape is [T-start, N, 3].
    """
    if backend not in ("numpy", "native", "auto"):
        raise ValueError("backend must be numpy, native or auto")
    if not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool)
               for i in (start, weeks)):
        raise TypeError("start and weeks must be integers")
    start, weeks = int(start), int(weeks)
    x = np.asarray(values)
    if x.ndim != 2 or not x.shape[1] or x.dtype.kind not in "fiu":
        raise ValueError("expected a real numeric [days, ATMs] panel")
    if not (weeks > 0 and 7 * weeks <= start < len(x)):
        raise ValueError("require weeks > 0 and 7 * weeks <= start < days")
    x = np.require(x, dtype=np.float64, requirements=["C", "A"])
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("withdrawals must be finite and nonnegative")
    out = np.empty((len(x) - start, x.shape[1], 3), dtype=np.float64)
    if backend == "native" or (backend == "auto" and _LIBRARY.is_file()):
        if _load_kernel()(x, *x.shape, start, weeks, out):
            raise MemoryError("could not allocate rolling weekday windows")
    else:
        _numpy(x, start, weeks, out)
    return out
