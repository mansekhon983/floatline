# Accelerating the weekly baseline

The question behind this benchmark is whether we can reuse last week's ordered observations when we score hundreds of thousands of ATM-days. The model remains the same across both implementations. For each ATM and target day `t`, we estimate P10, P50 and P90 using exactly the observations at `t−7, t−14, …, t−7W`. The default `W` is eight weeks.

## Reproduce on Linux

Run from the repository root with NumPy installed. A C++17 compiler is needed only for the native path.

```bash
c++ -std=c++17 -O3 -fPIC -shared native/seasonal.cpp -o native/libseasonal.so
pixi run python -m unittest discover -s tests -p test_seasonal.py -v
python scripts/bench_native.py
```

`floatline.seasonal.weekday_quantiles(panel, start, weeks=8, backend="auto")` returns a float64 array with shape `(days - start, ATMs, 3)`. The caller supplies one row per consecutive day, with the first forecast on zero-based row `start`. Zero is an observation. The function rejects missing, infinite and negative values.

The default uses the local library when present and falls back to NumPy when absent. Set `backend="numpy"` or `backend="native"` to pin an implementation. Compilation is explicit. An incompatible library fails visibly when loaded. Rebuild it after changing the C++ source and restart any process using it.

## Implementation

The NumPy path views the daily series as overlapping windows, takes one day in seven, and sorts contiguous batches along the last axis. The sorted copy has a target size of 4 MiB, with a minimum batch of one day.

The C++ path traverses one weekday at a time. For each ATM it sorts the initial window once. For the next forecast on that weekday, it finds the outgoing value by binary search and shifts the intervening values to insert the new observation. Repeated amounts are interchangeable. Each update needs at most `W−1` shifts. Scratch space is `8 × ATMs × W` bytes, excluding the input and output arrays. A single ctypes call handles the whole panel.

Both versions use linear interpolation at rank `(W−1) × p`. Tests compare each one independently to `np.quantile(method="linear")` on repeated values, zero histories, fractional amounts, non-contiguous input and multiple window lengths. A separate test perturbs one observation and checks that forecasts only change from the next matching weekday onward. Avoid fast-math compiler flags. On platforms that fuse floating-point operations, add `-ffp-contract=off` if needed for exact parity.

## Measured runtime

One local run on an Intel Core i5-8600 with GCC 15.2, Python 3.14.11 and NumPy 2.5.5. The deterministic synthetic workload has 1,095 daily rows and 1,024 ATMs. Forecasts begin on row 365, giving 747,520 ATM-days and 2,242,560 quantile values per window length.

| Weeks | Vectorized NumPy | C++17 | NumPy time / C++ time | Values equal |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 46.60 ms | 22.35 ms | 2.08× | 100% |
| 52 | 183.32 ms | 47.03 ms | 3.90× | 100% |

Each timing is the median of ten calls after a warm-up and exact equality check. The script alternates execution order. Timings include validation, output allocation and the Python-to-native call. They exclude panel generation, library loading, model training, calibration and report rendering. These numbers apply only to the seasonal baseline. For a three-ATM analysis, the absolute time saved is small. The NumPy path keeps this experiment portable.
