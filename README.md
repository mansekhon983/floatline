# Floatline

How much cash should an ATM have tomorrow? Too little and it runs out. Too much and the extra cash sits there doing nothing.

Floatline predicts how much money will be withdrawn from each ATM tomorrow. It gives a low, middle and high estimate, not just one number. Then it lets you test how much cash to load and what that costs.

**[Open the live demo](https://mansekhon983.github.io/floatline/demo/)**

![Forecasts and real withdrawals for one ATM over 26 weeks](demo/figure.svg)

## What is in it

- A small PyTorch model that predicts tomorrow's withdrawals for every ATM.
- A gradient boosting model trained on the same inputs, to check whether the neural network is really needed.
- Two real datasets: 3 ATMs in Tehran and 111 ATMs in the UK (the NN5 competition data).
- A data pipeline in SQLite and PySpark that cleans 15.6 million fake transactions into daily totals.
- A C++ version of the simplest forecast, which ran 2.08x faster than NumPy with the same results.
- A web dashboard for comparing models and planning cash.
- An alarm that goes off when the forecasts start going wrong.

## Results

I tested each model on the last 182 days of each dataset. The models never saw those days during training. The main score is WAPE: total error divided by total withdrawals, so lower is better.

| Model | Tehran (3 ATMs) | UK NN5 (111 ATMs) |
| --- | ---: | ---: |
| Neural network | 27.19% | 18.12% |
| Gradient boosting | 26.60% | 16.98% |
| Median of the last 8 same weekdays | 32.12% | 21.35% |
| Same day last week | 37.33% | 26.08% |

Both learned models beat the simple forecasts. The neural network and gradient boosting did about the same. Their difference was not statistically significant on either real dataset. So most of the gain comes from the inputs I built, not from the type of model.

The models aim to keep 80% of real values inside their low to high range. They landed between 78.21% and 80.77%.

**Where it went wrong.** In the last 4 weeks of the Tehran data, withdrawals dropped sharply. The network's error jumped from 24.46% to 56.71%. The alarm caught this on Feb 25, 2020. On the UK data the alarm went off around Christmas, because the models know nothing about holidays.

More detail is in [docs/evaluation.md](docs/evaluation.md).

## The data pipeline

To test the pipeline at scale, I generate fake transaction data with errors mixed in on purpose: bad values, repeated transactions and transactions that contradict each other. The pipeline accounts for every row.

| Fake ATMs | Transactions in | Kept | Daily totals |
| ---: | ---: | ---: | ---: |
| 12 | 1,576,370 | 1,545,932 | 8,760 |
| 120 | 15,611,444 | 15,310,001 | 87,600 |

SQLite processed the 120 ATM set in 54.3 seconds. The Spark job gave exactly the same daily totals as SQLite on the 12 ATM set. See [docs/etl.md](docs/etl.md).

## Try the demo

1. Pick Historical, 3 ATMs (Tehran) and switch between the models. The chart shows one ATM, and the numbers at the top cover all of them.
2. Choose 4 weeks to see what happened when withdrawals dropped.
3. Open Cash planner. Move the buffer slider and set how much worse running out is than holding extra cash. It shows the cost of each model next to a simple rule: last 28 days' average plus 30%.
4. Pick Synthetic, 120 ATMs and open View SQLite audit to see how the 15.6 million transactions were cleaned.

The demo is one HTML file with its data inside it. You can also download [demo/index.html](demo/index.html) and open it in any browser.

## Run it yourself

You need Linux and [Pixi](https://pixi.sh). Pixi installs everything else, including Python, PyTorch and a C++ compiler.

```bash
pixi install --locked
pixi run train         # Tehran data
pixi run nn5           # UK data
pixi run synthetic     # fake data pipeline, 12 ATMs
pixi run test
pixi run benchmark     # C++ vs NumPy
pixi run portfolio     # rebuild everything and the dashboard (about 2 GB of space)
pixi run -e spark spark-test
pixi run -e browser browser-check
```

Your own data should be a CSV with the columns date, atm, amount. It needs one row per ATM per day, with no missing days, and at least 434 days.

## More docs

- [How the model works](docs/neural.md)
- [How it was tested](docs/evaluation.md)
- [Data pipeline and Spark](docs/etl.md)
- [C++ speedup](docs/native.md)
- [Similar projects I compared against](docs/related-work.md)

## License and data

The code is under the [MIT License](LICENSE). The datasets keep their own terms. The Tehran data is from the [study authors](https://github.com/af551515/Forecasting_ATM_Cash_Demand) ([paper](https://doi.org/10.1007/s42979-021-01000-0)). NN5 is from the [Monash forecasting archive](https://doi.org/10.5281/zenodo.4656110) under CC BY 4.0 (Crone, 2008). Both are downloaded when you run the code. The demo only includes the test days.
