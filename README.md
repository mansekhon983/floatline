# Floatline

**How much cash should an ATM have tomorrow, and how often will that amount fall short?** Floatline forecasts withdrawals one day ahead, then replays the consequences of different cash buffers. A PyTorch model reduced weighted error from **32.12% to 27.19%** on published withdrawals. A separate SQL benchmark processed **15.6 million simulated events**. Both experiments run in the same offline dashboard.

**[Open the combined demo](demo/index.html)** · [Recorded metrics](demo/results.json) · [Evaluation design](docs/evaluation.md)

Download the HTML file and open it in a browser. On GitHub, use **Download raw file**. The report includes its data and needs no server or packages. The **Dataset** menu switches between three historical ATMs and two simulated networks of 12 and 120 ATMs. Each has separate training, calibration, testing and CSV exports.

![A residential ATM's forecasts and observed withdrawals over 26 weeks, with network WAPE of 27.19%, 32.12% and 37.33% for the neural, median and weekly models](demo/figure.svg)

## A one-minute experiment

1. Start with **Historical · 3 ATMs** and pick **Business** in the location menu. Switch between **Last week** and **Quantile network**. The line chart shows one ATM. The numbers above it summarize all locations.
2. Turn rolling calibration off and on. The interval changes while the median stays fixed. Select **4 weeks** to see how the models responded when withdrawals dropped.
3. In **Cash planner**, set the buffer to 50%. Turn on the daily cash cap and watch the trade-off between unused cash and shortfalls. Export the daily decisions to CSV.
4. Select **Synthetic · 120 ATMs**. Expand **View SQLite audit** to trace 15,611,444 raw events to 87,600 daily totals. Return to **Forecasts** and choose any of the 120 machines. The model and period settings carry over.

## Historical results

The [study dataset](https://github.com/af551515/Forecasting_ATM_Cash_Demand) covers three Tehran ATMs over 1,095 days. The final 182 days yield 546 held-out ATM-days. Each prediction uses only observations available before its date. The network shares **1,507 parameters** across all locations.

| One-day model | WAPE ↓ | MAE ↓ | Interval coverage | Mean width ↓ | Interval score ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch quantile network | **27.19%** | **14.80M** | 78.21% | **47.04M** | **74.13M** |
| Median of eight matching weekdays | 32.12% | 17.49M | 78.94% | 54.71M | 87.45M |
| Same day last week | 37.33% | 20.32M | 80.77% | 64.60M | 100.61M |

M denotes millions of source units. WAPE divides total absolute error by total withdrawals. Intervals target **80% coverage**. The interval score penalizes both width and misses. A narrow band alone can be misleading.

The network reduced WAPE by **4.93 percentage points** against the stronger baseline. A paired seven-day block bootstrap gave a descriptive 95% interval of 2.00–7.87 points. The most important limitation showed up in the final four weeks. Average withdrawals nearly halved and network WAPE rose from 24.46% in the first 22 weeks to **56.71%**. [Inspect the breakdown and assumptions](docs/evaluation.md).

## Synthetic scale tests

The SQL experiment starts with event IDs, dates, machine IDs and amounts. The generator injects malformed values, repeated events and contradictory records. The pipeline accounts for every row and checks the output against totals computed before corruption. Each network trains a separate model using the same code as the historical study.

| Simulated machines | Input events | Accepted | Daily totals | Held-out ATM-days | Neural WAPE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 1,576,370 | 1,545,932 | 8,760 | 2,184 | 13.70% |
| 120 | 15,611,444 | 15,310,001 | 87,600 | 21,840 | 12.50% |

The generator imposes weekday and payday patterns. Model accuracy on these simulations tells us how the implementation handles those assumptions. Use the historical study to judge performance on observed withdrawals.

## Reproduce

Install [Pixi](https://pixi.sh) on Linux x86-64. Pixi provides Python, CPU-only PyTorch, GNU Make and a C++17 compiler from the lock file, so nothing else is required. From the project root run

```bash
pixi install --locked
pixi run train
pixi run predict
pixi run test
pixi run benchmark
pixi run portfolio
pixi run -e spark spark-test        # Spark vs SQLite parity, Python 3.11 + Java 17
pixi run -e browser browser-check   # drive the saved demo and a fresh run in Chromium
```

Pixi keeps each environment under `.pixi/envs/`. `default` runs everything except Spark. `spark` is separate because Spark 3.5.8 needs Python 3.11, and `browser` adds Playwright. The first historical run downloads and verifies the published CSV. Once installed, the simulations work offline. For a separate Python 3.11+ setup, install `requirements.txt` in an activated virtual environment and use the Make targets listed in `Makefile`. The training and prediction targets are `make run` and `make predict`.

The historical experiment writes `build/tehran/index.html`, `replay.json`, `predictions.csv`, `results.json`, `weights.pt`, `contract.json` and `next.json`. The saved checkpoint can score the day following an updated history without retraining. The historical replay ends in 2020. Its next date is a historical example.

To rebuild the **combined report**, run `pixi run portfolio`. This executes all three experiments and writes `build/portfolio/index.html`, `results.json` and `figure.svg`. Allow about 2 GB of temporary and output storage. For completed individual runs, use `pixi run python -m floatline.portfolio --build build --out build/portfolio` to assemble the dashboard without retraining. The assembler checks site identities, dates, source hashes, forecast dimensions and audit counts before combining them.

| Task | Command |
| --- | --- |
| Use a previously downloaded source CSV | `pixi run python scripts/fetch.py /path/to/DataSet.csv` |
| Train on a local daily CSV or Spark CSV folder | `pixi run python -m floatline run daily.csv --out build/custom` |
| Forecast from a saved run and updated history | `pixi run python -m floatline predict updated.csv --out build/custom` |
| Generate events, audit with SQLite and train on 12 synthetic ATMs | `pixi run synthetic` |
| Run the larger synthetic workload with 120 ATMs | `pixi run scale120` |
| Compile the optional C++17 kernel and benchmark both backends | `pixi run benchmark` |
| Exercise native parity and the Python pipeline | `pixi run test` |

Daily CSVs use the header `date,atm,amount`. Supply one finite, nonnegative total per machine per calendar day, at least 434 days, with ISO dates and consistent units. Missing rows fail validation. See the [event schema and Spark commands](docs/etl.md) for transaction-level input.

## Engineering results

- **ETL.** A local SQLite run validated and aggregated 15,611,444 synthetic events into 87,600 daily totals in 54.3 seconds on a memory-backed filesystem. It rejected invalid rows, collapsed duplicates and excluded all conflicting copies of an ID. The final checksum matched totals computed before injecting errors. [Benchmark records](docs/benchmarks/scale120.json)
- **Distributed processing.** The PySpark version uses native SQL expressions, grouped extrema and partitioned output. A separate [CI workflow](.github/workflows/spark.yml) checks parity across files. On the 12-ATM workload (about 1.57M events), `spark-submit --master local[2]` produced a daily panel byte-identical to SQLite's in 17.7 s wall time. Reported throughput figures come from SQLite.
- **Native optimization.** The rolling C++ implementation updates an ordered history separately for each weekday. It matched vectorized NumPy across 747,520 synthetic ATM-days and ran about 2× faster for the eight-week baseline. [Method and timings](docs/native.md)
- **Forecasting.** A [shared residual network](docs/neural.md) learns three ordered quantiles. A [walk-forward evaluation](floatline/evaluation.py) recalibrates each ATM using the previous 112 observed days. The [dashboard](web/) recomputes metrics and policy outcomes locally.

The event workload and the native timing workload are separate simulations. Neither contributes observations to the historical evaluation.
