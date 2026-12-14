# Evaluation and model limitations

## Data lineage

The [study](https://doi.org/10.1007/s42979-021-01000-0) reports withdrawals at three ATMs of a private bank in Tehran, one each in a residential, business and shopping area. The [authors’ data repository](https://github.com/af551515/Forecasting_ATM_Cash_Demand) supplies daily totals and a mean column.

[The importer](../floatline/data.py) removes the redundant mean, maps the three columns to ATM1–ATM3 and keeps the original numeric strings. It verifies the normalized file against SHA-256 `2a5448a760b475a7996329f75c5d436cfd7d333baabec35fda523c2707b29102`. The 3,285 observations include 77 recorded zeros. No new values were imputed. Source preparation before publication cannot be reconstructed from the file alone. Any corrections or imputations already present upstream remain a limitation.

The training CSV is fetched separately. The historical view of the combined demo contains the test observations, model estimates and evaluation metadata. Amounts remain in source units. No currency conversion, Canadian data or customer identifiers are involved. This evaluation uses a new forecasting protocol and should not be compared directly with the paper’s reported scores.

## Time boundaries

| Stage | Inclusive dates | Days | Purpose |
| --- | --- | ---: | --- |
| Initial history | Mar 21 – May 15, 2017 | 56 | Construct the first feature window |
| Training | May 16, 2017 – Mar 7, 2019 | 661 | Fit 1,983 ATM-day examples |
| Validation | Mar 8 – May 30, 2019 | 84 | Pick a checkpoint by normalized pinball loss |
| Initial calibration | May 31 – Sep 19, 2019 | 112 | Collect out-of-sample interval errors |
| Test | Sep 20, 2019 – Mar 19, 2020 | 182 | Score all models on the same 546 outcomes |

For forecast date `t`, the last observed day is `t−1`. Yesterday’s total can be used immediately, including during the test. This assumes synchronized, complete daily feeds. The [network weights](neural.md) remain frozen. Calendar features are known in advance. The experiment never requires tomorrow’s peer observations. Shuffling is limited to training examples after features and splits have been constructed.

The saved CPU experiment used Python 3.14.11, NumPy 2.5.5, PyTorch 2.15.0+cu134, seed 42 and one Torch computation thread. Epoch 79 had the lowest validation loss in 80 epochs. The CLI fixes the thread count. Floating-point reduction order, library versions and hardware can change training trajectories even with the same seed. The [reference results](benchmarks/historical.json) retain the full precision scores and split dates.

## Interval calibration

For each site and day, let `L, M, U` denote the unadjusted lower, median and upper estimates. Store the signed score `max(L − observed, observed − U)`. Negative scores indicate observations inside the band. For the next day, take the 91st smallest of the last 112 scores, using `ceil((112+1) × 0.8)`. Call this correction `c`.

```text
lower = max(0, min(M, L − c))
upper = max(M, U + c)
```

This rolling adaptation of conformalized quantile regression permits expansion and contraction. The median is unchanged. It also gives the last-week point baseline an interval by using its historical absolute errors. The raw version of that baseline is a point. Forecast errors can be dependent and their distribution can shift, so an exchangeability-based coverage guarantee is inappropriate. The neural band covered 75.09% of outcomes before calibration and 78.21% after, still below the 80% target.

## Scoring and uncertainty

- **MAE** is mean absolute median error, measured in original units.
- **WAPE** is the sum of absolute median errors divided by total observed withdrawals across the selected ATM-days. Zeros contribute to the numerator. A zero denominator is reported as undefined. Busier machines exert more influence, so the report includes site-level errors.
- **Coverage** is the fraction of observations inside the closed interval. **Width** is the mean gap between its endpoints.
- **Interval score** at 80% averages the width plus ten times the distance of an observation outside the interval. A wide interval can cover most cases while scoring poorly.

The [comparison code](../floatline/evaluation.py) draws 2,000 paired moving-block bootstrap samples with replacement. Each draw concatenates 26 seven-day runs. Every run uses the same dates across sites and models. The statistic is baseline WAPE minus neural WAPE, recomputed with the resampled denominator. The percentile interval describes variation in these observations with a fixed trained model and block length. It does not capture training uncertainty or predict future regimes.

## Where it failed

| Test slice | Daily withdrawal per ATM | Neural MAE | Neural WAPE |
| --- | ---: | ---: | ---: |
| First 22 weeks | 58.91M | 14.41M | 24.46% |
| Final 4 weeks | 29.93M | 16.97M | 56.71% |

During the final four weeks the model overpredicted by 12.27M per ATM-day on average. Much of the rise in relative error came from the smaller denominator. A monitoring system should track volume, signed bias and error in original units alongside relative error. The timing alone cannot establish why demand changed.

Full-period WAPE ranged from 22.08% at the residential machine to 34.91% at the business machine. Three locations cannot establish geographic generalization. This is an evaluation by location, with no protected-class attributes or basis for demographic fairness claims.

## Policy replay

Each morning, start from the median and add a configurable fraction of the gap to the calibrated upper endpoint. An optional fleet cap is the previous 28 days’ mean total withdrawal. If a day’s proposed allocation exceeds it, scale each machine by the same factor. The cap is common to models, though actual spending can differ. No future balance or realized withdrawal enters the allocation.

For a target `a` and recorded withdrawal `y`, shortfall is `max(y−a, 0)` and unused cash is `max(a−y, 0)`. Sum over ATMs before averaging by day. A day is fully covered for an ATM if `a ≥ y`. At a 50% buffer the neural policy covered 80.77% of historical ATM-days. Enabling the common cap reduced coverage to 58.61% and reduced daily unused cash from 52.77M to 28.46M across the three sites.

These are retrospective scenarios with a daily reset. Recorded withdrawals may already be limited by cash on hand. No balances, denominations, delivery routes, failed transactions or service costs are recorded. The replay cannot identify actual stockouts, dollar savings or an optimal refill schedule. The original data owner would need to supply those fields and validate the policy prospectively.

## Separate scale experiments

The demo opens on the historical study. Each **Synthetic** option uses its own seeded event generator run and matching [SQLite audit](etl.md). These panels begin January 1, 2022 and end December 31, 2023. The final 182 days begin July 3, 2023. Their networks train independently. Neither synthetic run contributes any observations, parameters or calibration scores to the historical network.

The 12-ATM and 120-ATM runs yield 2,184 and 21,840 held-out predictions per model respectively. The combined [results file](../demo/results.json) separates the studies under `historical`, `synthetic12` and `synthetic120`. CSV exports carry a dataset column for every row. The historical export uses the source identifier `tehran`. The initial cap for each synthetic run uses that network’s own 28 days before the test.

## Reproduction and checks

`make native test` checks the reference implementation, C++ parity, input validation, missing days, duplicates, order constraints, seed stability, future perturbations, the cap’s information boundary and saved checkpoint replay at three dates. `make run` refreshes the output in `build/tehran`. `make portfolio` rebuilds the combined HTML from all three experiments. The [browser smoke test](../scripts/browser_check.py) compares each dashboard model and calibration setting with the Python results and exercises controls and CSV export at phone and desktop widths.

For the method behind the interval correction, see [Romano, Patterson and Candès, Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222). The time-ordered rolling window and median clipping are choices in this project.
