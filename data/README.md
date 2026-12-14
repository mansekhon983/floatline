# Daily observations

Run `make run` from the repository root to download and verify the [authors’ CSV](https://github.com/af551515/Forecasting_ATM_Cash_Demand/blob/main/DataSet.csv). To import an existing copy, use `python scripts/fetch.py /path/to/DataSet.csv`. The resulting `data/tehran.csv` stays local. The [evaluation notes](../docs/evaluation.md) explain its origin, split dates and limitations.

Use `make synthetic` to exercise the event pipeline without a download. This separately generated panel lives under `build/scale`.
