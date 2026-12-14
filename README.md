# Floatline

**How much cash should an ATM have tomorrow, and how often will that amount fall short?** Floatline forecasts withdrawals one day ahead, then replays the consequences of different cash buffers. It pairs a small PyTorch model with a SQL pipeline, a C++ baseline and an interactive report that runs offline.

**[Open the synthetic demo](demo/index.html)** · [Recorded metrics](demo/results.json) · [Evaluation design](docs/evaluation.md)

Download the HTML file and open it in a browser. On GitHub, use **Download raw file**. The report includes its data and needs no server or packages.

![Synthetic ATM replay and model comparison on a 12-machine network](demo/figure.svg)

## From transactions to forecasts

This demo uses **synthetic events**. Run `make synthetic` to generate the panel, validate the ETL and train the models. SQLite processed 1,576,370 event rows across 12 ATMs. The aggregated totals matched the generator for all 8,760 machine-days. The held-out replay has 2,184 ATM-days. The neural model achieved 13.70% WAPE versus 14.93% for the eight-week weekday median and 20.92% for last week.

The separate historical study below tests a much smaller, more volatile panel. Its [metrics](docs/benchmarks/historical.json) are independent of this simulation.

## A one-minute experiment

1. Pick **A02** in the location menu. Switch between **Last week** and **Quantile network**. The line chart shows one ATM. The numbers above it summarize all locations.
2. Turn rolling calibration off and on. The interval changes while the median stays fixed. Select **4 weeks** to inspect a shorter period.
3. In **Cash planner**, set the buffer to 50%. Turn on the daily cash cap and watch the trade-off between unused cash and shortfalls. Export the daily decisions to CSV.

## Historical results

The [study dataset](https://github.com/af551515/Forecasting_ATM_Cash_Demand) covers three Tehran ATMs over 1,095 days. The final 182 days yield 546 held-out ATM-days. Each prediction uses only observations available before its date. The network shares **1,507 parameters** across all locations.

| One-day model | WAPE ↓ | MAE ↓ | Interval coverage | Mean width ↓ | Interval score ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch quantile network | **27.19%** | **14.80M** | 78.21% | **47.04M** | **74.13M** |
| Median of eight matching weekdays | 32.12% | 17.49M | 78.94% | 54.71M | 87.45M |
| Same day last week | 37.33% | 20.32M | 80.77% | 64.60M | 100.61M |

M denotes millions of source units. WAPE divides total absolute error by total withdrawals. Intervals target **80% coverage**. The interval score penalizes both width and misses. A narrow band alone can be misleading.

The network reduced WAPE by **4.93 percentage points** against the stronger baseline. A paired seven-day block bootstrap gave a descriptive 95% interval of 2.00–7.87 points. The most important limitation showed up in the final four weeks. Average withdrawals nearly halved and network WAPE rose from 24.46% in the first 22 weeks to **56.71%**. [Inspect the breakdown and assumptions](docs/evaluation.md).

## Reproduce

Use Python 3.11+ on Linux. CPU is sufficient. The first historical run downloads the public source CSV and checks its normalized SHA-256. The synthetic path works offline once the dependencies are installed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make run
make predict
make test
```

The experiment writes `build/tehran/index.html`, `predictions.csv`, `results.json`, `weights.pt`, `contract.json` and `next.json`. The saved checkpoint can score the day following an updated history without retraining. The bundled replay ends in 2020. Its next date is a historical example.

| Task | Command |
| --- | --- |
| Use a previously downloaded source CSV | `python scripts/fetch.py /path/to/DataSet.csv` |
| Train on a local daily CSV or Spark CSV folder | `python -m floatline run daily.csv --out build/custom` |
| Forecast from a saved run and updated history | `python -m floatline predict updated.csv --out build/custom` |
| Generate events, audit with SQLite and train on 12 synthetic ATMs | `make synthetic` |
| Run the larger synthetic workload with 120 ATMs | `make scale120` |
| Compile the optional C++17 kernel and benchmark both backends | `make bench` |
| Exercise native parity and the Python pipeline | `make native test` |

Daily CSVs use the header `date,atm,amount`. Supply one finite, nonnegative total per machine per calendar day, at least 434 days, with ISO dates and consistent units. Missing rows fail validation. See the [event schema and Spark commands](docs/etl.md) for transaction-level input.

## Engineering results

- **ETL.** A local SQLite run validated and aggregated 15,611,444 synthetic events into 87,600 daily totals in 54.3 seconds on a memory-backed filesystem. It rejected invalid rows, collapsed duplicates and excluded all conflicting copies of an ID. The final checksum matched totals computed before injecting errors. [Benchmark records](docs/benchmarks/scale120.json)
- **Distributed processing.** The PySpark version uses native SQL expressions, grouped extrema and partitioned output. A separate [CI workflow](.github/workflows/spark.yml) checks parity across files. Spark was unavailable on the benchmark host. All reported throughput comes from SQLite.
- **Native optimization.** The rolling C++ implementation updates an ordered history separately for each weekday. It matched vectorized NumPy across 747,520 synthetic ATM-days and ran about 2× faster for the eight-week baseline. [Method and timings](docs/native.md)
- **Forecasting.** A [shared residual network](docs/neural.md) learns three ordered quantiles. A [walk-forward evaluation](floatline/evaluation.py) recalibrates each ATM using the previous 112 observed days. The [dashboard](web/) recomputes metrics and policy outcomes locally.

The event workload and the native timing workload are separate simulations. Neither contributes observations to the historical evaluation.
