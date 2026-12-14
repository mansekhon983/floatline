"""Benchmark the complete weekday baseline call, with identical inputs."""

import argparse
import platform
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floatline.seasonal import weekday_quantiles


def make_panel(days, atms):
    """Generate a deterministic workload with weekday effects, ties and zeros."""
    rng = np.random.default_rng(42)
    pattern = rng.uniform(0.6, 1.4, size=(7, atms))
    scale = rng.uniform(100, 1000, size=atms)
    panel = rng.lognormal(0, 0.3, size=(days, atms)) * pattern[np.arange(days) % 7]
    panel = np.rint(panel * scale)
    panel[rng.random(panel.shape) < 0.02] = 0
    return panel


def benchmark(panel, start, weeks, repeats):
    # Warm both paths, load the shared object, and check *all* results before timing.
    reference = weekday_quantiles(panel, start, weeks, "numpy")
    candidate = weekday_quantiles(panel, start, weeks, "native")
    np.testing.assert_array_equal(candidate, reference)
    count = reference.size // 3
    del reference, candidate

    timings = {"numpy": [], "native": []}
    for i in range(repeats):
        for backend in (timings if i % 2 == 0 else reversed(timings)):
            before = perf_counter()
            result = weekday_quantiles(panel, start, weeks, backend)
            timings[backend].append((perf_counter() - before) * 1000)
            del result
    numpy_ms, native_ms = map(median, timings.values())
    print(f"{weeks:>2} weeks | {count:,} ATM-days | exact match | "
          f"NumPy {numpy_ms:.2f} ms | C++ {native_ms:.2f} ms | {numpy_ms / native_ms:.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atms", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.atms, args.repeats) <= 0:
        parser.error("--atms and --repeats must be positive")
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | "
          f"1,095 days x {args.atms:,} simulated ATMs | median of {args.repeats} runs")
    panel = make_panel(1095, args.atms)
    for weeks in (8, 52):
        benchmark(panel, 365, weeks, args.repeats)


if __name__ == "__main__":
    main()
