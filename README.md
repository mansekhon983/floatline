# Floatline

**How much cash should an ATM have tomorrow, and how often will that amount fall short?** Floatline forecasts withdrawals one day ahead, then prices the consequences of different cash buffers. On two public datasets (3 Tehran ATMs and the 111-ATM NN5 competition panel), quantile models built on the same 28 history features cut weighted error by 3–6 points against the strongest seasonal baseline. A gradient-boosted model and a PyTorch network were statistically tied, so the gain comes from the features and quantile training rather than the network. A separate SQL benchmark processed **15.6 million simulated events**. Everything runs in one offline dashboard.

**[Open the live demo](https://mansekhon983.github.io/floatline/demo/)** · [Recorded metrics](demo/results.json) · [Evaluation design](docs/evaluation.md)

The demo is a single self-contained HTML file ([source](demo/index.html)) with its data embedded, so it needs no server. To run it offline, download the file and open it in a browser. The **Dataset** menu switches between two historical panels (3 Tehran ATMs, 111 UK ATMs) and two simulated networks of 12 and 120 ATMs. Each has separate training, calibration, testing and CSV exports.

![A residential ATM's forecasts and observed withdrawals over 26 weeks, with network WAPE of 27.19%, 26.60%, 32.12% and 37.33% for the network, gradient boosting, median and weekly models](demo/figure.svg)

## A one-minute experiment

1. Start with **Historical · 3 ATMs** and pick **Business** in the location menu. Switch between **Last week** and **Quantile network**. The line chart shows one ATM. The numbers above it summarize all locations.
2. Turn rolling calibration off and on. The interval changes while the median stays fixed. Select **4 weeks** to see how the models responded when withdrawals dropped.
3. In **Cash planner**, set the buffer to 50% and the shortfall cost to 9× an idle unit. Compare each forecast's cost per day with the 28-day mean + 30% rule of thumb, then turn on the daily cash cap. Export the daily decisions to CSV.
4. Select **Synthetic · 120 ATMs**. Expand **View SQLite audit** to trace 15,611,444 raw events to 87,600 daily totals. Return to **Forecasts** and choose any of the 120 machines. The model and period settings carry over.

## Historical results

The [study dataset](https://github.com/af551515/Forecasting_ATM_Cash_Demand) covers three Tehran ATMs over 1,095 days. The final 182 days yield 546 held-out ATM-days. Each prediction uses only observations available before its date. The network shares **1,507 parameters** across all locations.

| One-day model | WAPE ↓ | MAE ↓ | Interval coverage | Mean width ↓ | Interval score ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch quantile network | 27.19% | 14.80M | 78.21% | **47.04M** | **74.13M** |
| Gradient-boosted quantiles, same inputs | **26.60%** | **14.49M** | 78.39% | 50.19M | 74.43M |
| Median of eight matching weekdays | 32.12% | 17.49M | 78.94% | 54.71M | 87.45M |
| Same day last week | 37.33% | 20.32M | 80.77% | 64.60M | 100.61M |

M denotes millions of source units. WAPE divides total absolute error by total withdrawals. Intervals target **80% coverage**. The interval score penalizes both width and misses. A narrow band alone can be misleading.

The network reduced WAPE by **4.93 percentage points** against the stronger baseline. A paired seven-day block bootstrap gave a descriptive 95% interval of 2.00–7.87 points. Gradient boosting, trained on the network's exact inputs, training days and validation window, scored 0.58 points better than the network (interval −0.28 to 1.78), a statistical tie. The most important limitation showed up in the final four weeks. Average withdrawals nearly halved and network WAPE rose from 24.46% in the first 22 weeks to **56.71%**. A [CUSUM bias alarm](docs/evaluation.md#monitoring), referenced only to the calibration period, first fired on Feb 25, 2020, four days into that drop. [Inspect the breakdown and assumptions](docs/evaluation.md).

## NN5: 111 UK ATMs

The [NN5 competition panel](https://doi.org/10.5281/zenodo.4656110) records daily withdrawals at 111 UK cash machines from March 1996 to May 1998. The final 182 days give 20,202 held-out ATM-days. Upstream gaps (0.9% of test ATM-days) were [filled from earlier observations only](floatline/nn5.py); scoring observed days alone changes WAPE by at most 0.18 points.

| One-day model | WAPE ↓ | Observed days only | Interval coverage |
| --- | ---: | ---: | ---: |
| PyTorch quantile network | 18.12% | 18.10% | 80.07% |
| Gradient-boosted quantiles, same inputs | **16.98%** | **17.00%** | 80.46% |
| Median of eight matching weekdays | 21.35% | 21.53% | 79.89% |
| Same day last week | 26.08% | 26.12% | 80.21% |

The network beat the weekday median by 3.23 points (interval 1.71–5.31). Boosting was 1.14 points ahead of the network (interval −0.05 to 3.12). The bias alarm fired around Christmas 1997, when no model has holiday inputs. Competition results used a 56-day horizon, so these one-day scores are not comparable with them.

## Synthetic scale tests

The SQL experiment starts with event IDs, dates, machine IDs and amounts. The generator injects malformed values, repeated events and contradictory records. The pipeline accounts for every row and checks the output against totals computed before corruption. Each network trains a separate model using the same code as the historical study.

| Simulated machines | Input events | Accepted | Daily totals | Held-out ATM-days | Network WAPE | Boosting WAPE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 1,576,370 | 1,545,932 | 8,760 | 2,184 | 13.70% | 12.51% |
| 120 | 15,611,444 | 15,310,001 | 87,600 | 21,840 | 12.50% | 12.29% |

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

To rebuild the **combined report**, run `pixi run portfolio`. This executes all four experiments and writes `build/portfolio/index.html`, `results.json` and `figure.svg`. Allow about 2 GB of temporary and output storage. For completed individual runs, use `pixi run python -m floatline.portfolio --build build --out build/portfolio` to assemble the dashboard without retraining. The assembler checks site identities, dates, source hashes, forecast dimensions and audit counts before combining them.

| Task | Command |
| --- | --- |
| Use a previously downloaded source CSV | `pixi run python scripts/fetch.py /path/to/DataSet.csv` |
| Train on a local daily CSV or Spark CSV folder | `pixi run python -m floatline run daily.csv --out build/custom` |
| Forecast from a saved run and updated history | `pixi run python -m floatline predict updated.csv --out build/custom` |
| Generate events, audit with SQLite and train on 12 synthetic ATMs | `pixi run synthetic` |
| Run the larger synthetic workload with 120 ATMs | `pixi run scale120` |
| Import NN5 (111 UK ATMs), run it and rescore on observed days only | `pixi run nn5` |
| Compile the optional C++17 kernel and benchmark both backends | `pixi run benchmark` |
| Exercise native parity and the Python pipeline | `pixi run test` |

Daily CSVs use the header `date,atm,amount`. Supply one finite, nonnegative total per machine per calendar day, at least 434 days, with ISO dates and consistent units. Missing rows fail validation. See the [event schema and Spark commands](docs/etl.md) for transaction-level input.

## Engineering results

- **ETL.** A local SQLite run validated and aggregated 15,611,444 synthetic events into 87,600 daily totals in 54.3 seconds on a memory-backed filesystem. It rejected invalid rows, collapsed duplicates and excluded all conflicting copies of an ID. The final checksum matched totals computed before injecting errors. [Benchmark records](docs/benchmarks/scale120.json)
- **Distributed processing.** The PySpark version uses native SQL expressions, grouped extrema and partitioned output. A separate [CI workflow](.github/workflows/spark.yml) checks parity across files. On the 12-ATM workload (about 1.57M events), `spark-submit --master local[2]` produced a daily panel byte-identical to SQLite's in 17.7 s wall time. Reported throughput figures come from SQLite.
- **Native optimization.** The rolling C++ implementation updates an ordered history separately for each weekday. It matched vectorized NumPy across 747,520 synthetic ATM-days and ran about 2× faster for the eight-week baseline. [Method and timings](docs/native.md)
- **Forecasting.** A [shared residual network](docs/neural.md) and a [gradient-boosted baseline](floatline/gbm.py) learn three ordered quantiles from identical inputs. A [walk-forward evaluation](floatline/evaluation.py) recalibrates each ATM using the previous 112 observed days. The [dashboard](web/) recomputes metrics and policy outcomes locally.

- **Monitoring and attribution.** A [two-sided CUSUM](floatline/monitor.py) watches the network-wide signed error once outcomes are known. Grouped permutation importance shows the network relies mostly on the same-weekday medians (+23 WAPE points on Tehran when shuffled).
- **Related work.** [Ten similar public projects](docs/related-work.md) and what Floatline adopted from them.

The event workload and the native timing workload are separate simulations. Neither contributes observations to the historical evaluation.

## License and data

Code is released under the [MIT License](LICENSE). Datasets keep their own terms. The Tehran panel comes from the [study authors' repository](https://github.com/af551515/Forecasting_ATM_Cash_Demand) ([paper](https://doi.org/10.1007/s42979-021-01000-0)). NN5 is from the [Monash Time Series Forecasting Archive](https://doi.org/10.5281/zenodo.4656110) under CC BY 4.0 (Crone, 2008). Both are downloaded at run time, and the saved demo includes only their test-period values for display.
