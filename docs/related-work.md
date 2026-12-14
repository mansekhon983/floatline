# Related projects and what Floatline took from them

Surveyed December 2026: public GitHub repositories on ATM cash demand forecasting and replenishment, plus the NN5 competition literature. The table lists the ideas that were adopted, and the ones that were not and why.

## Projects reviewed

| Project | Approach | Notable idea |
| --- | --- | --- |
| [grstanziola/atm-replenishment](https://github.com/grstanziola/atm-replenishment) | Quantile GBM, DuckDB warehouse, newsvendor policy, synthetic Panamanian data | Prices the policy with a critical ratio `Cu/(Cu+Co)`; shows "mean × 1.3" is worse than doing nothing; PSI and calibration monitors |
| [oonursoylu/atm-cash-replenishment-irp](https://github.com/oonursoylu/atm-cash-replenishment-irp) | MSc thesis: XGBoost at two quantiles feeding a CPLEX inventory-routing MILP | Uses the gap between a point and a safety quantile as a soft buffer; reports cost and stockouts on separate axes |
| [SyedaNimraFatima/ATMCashReplenishment](https://github.com/SyedaNimraFatima/ATMCashReplenishment) | EnbPI and Mondrian conformal intervals on semi-synthetic Pakistani data | Calibrates separately by day type (Eid, Chand Raat); flags cash-out days as censored demand |
| [EduardoPuglisevich/datafest-2024-atm-forecasting](https://github.com/EduardoPuglisevich/datafest-2024-atm-forecasting) | skforecast with LightGBM, OR-Tools CP-SAT scheduling | Shared multi-series model beat per-ATM models on 17 of 20 ATMs |
| [wioletabaj/atm-withdrawal-hierarchical-forecasting](https://github.com/wioletabaj/atm-withdrawal-hierarchical-forecasting) | Local harmonic regression vs a global LightGBM, Swiss ATMs | Local-vs-global comparison at ATM, region and country level |
| [szabopeter-dev/atm-cash-demand-forecasting](https://github.com/szabopeter-dev/atm-cash-demand-forecasting) | LSTM and GRU seq2seq, 5 horizons (IEEE SAMI 2026) | Multi-horizon evaluation |
| [alperaycoker/atm-cash-optimization](https://github.com/alperaycoker/atm-cash-optimization) | XGBoost, SHAP, Streamlit, SQLite prediction log | Input drift warning and monitoring database |
| [YounisJ/atm-cash-demand-forecaster](https://github.com/YounisJ/atm-cash-demand-forecaster) | Prophet, XGBoost, LightGBM, SARIMA ensemble | Cassette denomination planning |
| [rasyidstat/dilan](https://github.com/rasyidstat/dilan) | 1st place, Finhacks 2018 (10,000+ ATMs) | Per-series best-model selection |
| [syedahmad0786/cashcast](https://github.com/syedahmad0786/cashcast) | Holt-Winters and Chronos-Bolt zero-shot | Refuses to show a forecast that fails to beat the naive baseline |

The NN5 competition (111 UK ATMs) is the standard public benchmark. Its best entry, by Andrawis, Atiya and El-Shishiny (2011), averaged neural networks, Gaussian process regression and linear models.

## What changed in Floatline as a result

| Gap | Change |
| --- | --- |
| Only naive baselines; no tree model | Added a [gradient-boosted quantile baseline](../floatline/gbm.py) with the network's exact 28 inputs, training days and validation window. It matched or beat the network on every dataset (see the README). |
| Three real ATMs only | Added [NN5](../floatline/nn5.py): 111 UK ATMs, 791 days. The Monash gap-free copy fills gaps with whole-series medians, which use future values, so the importer fills gaps from earlier observations only and reports scores with and without those days. |
| Buffer chosen without costs | The cash planner takes a shortfall-to-idle cost ratio, shows the critical ratio, cost per day and the lowest-cost buffer (labelled in-sample), and adds a 28-day mean + 30% rule-of-thumb row. |
| Demand shift found only in hindsight | Added a [two-sided CUSUM](../floatline/monitor.py) on matured outcomes, referenced to the calibration period. |
| No input attribution | Added grouped permutation importance on the test period. |

## Not adopted, and why

- **Routing or MILP replenishment.** Needs vehicle, capacity and balance data that neither public dataset has. Inventing them would dominate the result.
- **Censored-demand flags.** Neither dataset records cash-outs.
- **Holiday and payroll calendars.** Supported by the evidence: the NN5 monitor alarms around Christmas 1997. Left as an open decision because it changes the headline model and needs per-country calendars (UK bank holidays; Iranian solar and lunar holidays for Tehran).
- **Foundation models (Chronos) and seq2seq.** A zero-shot baseline would be a useful extra row, but it adds a large dependency for a one-day horizon.
