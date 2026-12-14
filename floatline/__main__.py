"""Run a daily withdrawal backtest or score tomorrow using an existing run."""

import argparse
import csv
import json
from pathlib import Path

import torch

from .data import read_panel
from .pipeline import backtest, forecast, render, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "predict"])
    parser.add_argument("daily", type=Path, help="date,atm,amount CSV or Spark CSV folder")
    parser.add_argument("--out", type=Path, default=Path("build/run"), help="run directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    panel = read_panel(args.daily)
    if args.action == "predict":
        print(json.dumps(forecast(panel, args.out), indent=2, allow_nan=False))
        return

    summary, data = backtest(panel, args.out)
    write_json(args.out / "replay.json", data)
    render(data, args.out / "index.html")
    write_json(args.out / "next.json", forecast(panel, args.out))
    with (args.out / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "atm", "model", "actual", "lower", "median", "upper"])
        for name, predictions in data["models"].items():
            for day, actual, q in zip(data["dates"], data["actual"], predictions):
                for site, value, band in zip(panel.sites, actual, q):
                    writer.writerow([day, site, name, value, *band])
    for name, scores in summary["scores"].items():
        m = scores["adjusted"]
        wape = "n/a" if m["wape"] is None else f'{m["wape"]:.2%}'
        print(f'{name:10} WAPE {wape:>8}   coverage {m["coverage"]:.2%}   MAE {m["mae"]:,.2f}')
    print(f'Saved experiment to {args.out}  •  open {args.out / "index.html"}')


if __name__ == "__main__":
    main()
