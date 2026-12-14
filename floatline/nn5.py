"""Import the NN5 competition panel: 111 UK ATMs, daily withdrawals, 1996-1998.

Source: Monash Time Series Forecasting Archive, "NN5 Daily Dataset (with Missing
Values)", Zenodo record 4656110, CC BY 4.0. Crone (2008), NN5 forecasting
competition. The archive's gap-free copy fills each gap with a whole-series
weekday median, which uses future observations. This importer starts from the
copy with gaps and fills each one from earlier observations only, then writes a
mask so scores can be reported with and without the filled days.
"""

import argparse
import csv
import hashlib
import io
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np

from .data import NN5_SHA

URL = ("https://zenodo.org/api/records/4656110/files/"
       "nn5_daily_dataset_with_missing_values.zip/content")
ZIP_MD5 = "2529489455b2d9f730fbb3c65d39df88"
WEEKS = 8


def parse(archive: bytes) -> tuple[date, np.ndarray]:
    """Return the start date and a [day, ATM] array with NaN for missing values."""
    if hashlib.md5(archive).hexdigest() != ZIP_MD5:
        raise ValueError("Unexpected NN5 archive checksum. Inspect the upstream record.")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        text = z.read("nn5_daily_dataset_with_missing_values.tsf").decode("utf-8")
    rows = [line.split(":") for line in text.splitlines() if line.startswith("T")]
    starts = {r[1] for r in rows}
    if len(rows) != 111 or starts != {"1996-03-18 00-00-00"}:
        raise ValueError("The NN5 layout changed")
    series = [[np.nan if v == "?" else float(v) for v in r[2].split(",")] for r in rows]
    return date(1996, 3, 18), np.array(series).T


def causal_fill(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill a gap with the median of the site's last 8 observed same-weekday values.

    Falls back to the median of all earlier observations at that site. Only
    original observations are used, never earlier filled values.
    """
    filled, missing = x.copy(), np.isnan(x)
    for t, i in zip(*np.nonzero(missing)):
        same = x[t - 7::-7, i] if t >= 7 else np.array([])
        same = same[~np.isnan(same)][:WEEKS]
        if not len(same):
            same = x[:t, i][~np.isnan(x[:t, i])]
        if not len(same):
            raise ValueError(f"ATM {i + 1} has no observation before day {t}")
        filled[t, i] = np.median(same)
    return filled, missing


def write(path: Path, start: date, filled: np.ndarray, missing: np.ndarray) -> str:
    sites = [f"NN5-{i:03d}" for i in range(1, filled.shape[1] + 1)]
    out, mask = io.StringIO(), io.StringIO()
    w, m = csv.writer(out, lineterminator="\n"), csv.writer(mask, lineterminator="\n")
    w.writerow(["date", "atm", "amount"])
    m.writerow(["date", "atm"])
    for t in range(len(filled)):
        day = (start + timedelta(days=t)).isoformat()
        for i, site in enumerate(sites):
            w.writerow((day, site, f"{filled[t, i]:.10g}"))
            if missing[t, i]:
                m.writerow((day, site))
    data = out.getvalue().encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.with_name(path.stem + "_filled.csv").write_text(mask.getvalue(), encoding="utf-8")
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/nn5.csv"))
    parser.add_argument("--archive", type=Path, help="previously downloaded zip")
    args = parser.parse_args()
    mask = args.out.with_name(args.out.stem + "_filled.csv")
    if args.out.is_file() and mask.is_file() and not args.archive:
        if hashlib.sha256(args.out.read_bytes()).hexdigest() != NN5_SHA:
            raise ValueError(f"Unexpected cached data at {args.out}. Preserving the existing file.")
        print(f"Verified cached {args.out}")
        return
    if args.archive:
        archive = args.archive.read_bytes()
    else:
        for attempt in range(4):
            try:
                with urlopen(URL, timeout=60) as response:
                    archive = response.read(5_000_000)
                break
            except URLError:
                if attempt == 3:
                    raise
                time.sleep(5 * 2 ** attempt)
    start, x = parse(archive)
    filled, missing = causal_fill(x)
    digest = write(args.out, start, filled, missing)
    if digest != NN5_SHA:
        raise ValueError("Unexpected NN5 panel hash. Inspect the importer or upstream record.")
    print(f"Wrote {args.out}: {x.shape[1]} ATMs x {len(x)} days, "
          f"{int(missing.sum())} filled site-days, sha256 {digest}")


if __name__ == "__main__":
    main()
