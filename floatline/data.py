"""Normalize the published daily observations and enforce a complete panel."""

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from urllib.request import urlopen

import numpy as np

URL = "https://raw.githubusercontent.com/af551515/Forecasting_ATM_Cash_Demand/main/DataSet.csv"
TEHRAN_SHA = "2a5448a760b475a7996329f75c5d436cfd7d333baabec35fda523c2707b29102"
NN5_SHA = "bcaa183c1e371d11c29888cc971a5abcbbcc3ca55397129964a500282f41be9f"
SYNTHETIC_HASHES = {
    "6cf231020c218c53c9987d49b309282d5228f38ac5cb958eb2465807fce30b20": 12,
    "ac761703c934bf8cbe41583b5920edad575c1a8f4d3ead55de62b85a278dd09e": 120,
}


def normalize(source: bytes) -> bytes:
    reader = csv.reader(io.StringIO(source.decode("utf-8-sig")))
    if next(reader, None) != ["Date", "ATM 1", "ATM 2", "ATM 3", "ATM (mean)"]:
        raise ValueError("The published columns changed")
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["date", "atm", "amount"])
    for timestamp, a, b, c, _mean in reader:
        day = date.fromisoformat(timestamp.removesuffix(" 00:00:00"))
        for i, amount in enumerate((a, b, c), start=1):
            writer.writerow((day.isoformat(), f"ATM{i}", amount))
    return output.getvalue().encode()


def fetch(path: Path, source: Path | None = None) -> None:
    if path.exists():
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != TEHRAN_SHA:
            raise ValueError(f"Unexpected cached data at {path}. Preserving the existing file.")
        if source is None:
            return
    if source:
        raw = source.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            raw = response.read(1_000_000)
    data = normalize(raw)
    if hashlib.sha256(data).hexdigest() != TEHRAN_SHA:
        raise ValueError("Unexpected data hash. Inspect the upstream file before using it.")
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as handle:
        handle.write(data)


@dataclass(frozen=True)
class Panel:
    days: list[date]
    sites: list[str]
    values: np.ndarray
    digest: str

    @property
    def source(self):
        if self.digest == TEHRAN_SHA:
            return "tehran"
        if self.digest == NN5_SHA:
            return "nn5"
        if self.digest in SYNTHETIC_HASHES:
            return "synthetic"
        return "custom"


def read_panel(path: Path) -> Panel:
    """Accept one daily CSV or the part files of a Spark CSV directory."""
    paths = sorted(path.glob("part-*.csv")) if path.is_dir() else [path]
    rows = {}
    for part in paths:
        raw = part.read_bytes()
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        if next(reader, None) != ["date", "atm", "amount"]:
            raise ValueError("Expected CSV columns date,atm,amount")
        for day, site, amount in reader:
            d = date.fromisoformat(day)
            if d.isoformat() != day or not re.fullmatch("[A-Z][A-Z0-9_-]{0,31}", site):
                raise ValueError(f"Invalid date or ATM on line {reader.line_num}")
            value = float(amount)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid withdrawal on {day} at {site}")
            if (d, site) in rows:
                raise ValueError(f"Duplicate withdrawal total on {day} at {site}")
            rows[d, site] = amount
    if not rows:
        raise ValueError("No daily observations")
    days = sorted({d for d, _ in rows})
    sites = sorted({s for _, s in rows})
    if len(days) * len(sites) != len(rows) or days[0] + timedelta(days=len(days) - 1) != days[-1]:
        raise ValueError("Missing observations. Each site needs every calendar day.")
    # Canonical row order makes the same panel identifiable across Spark shards.
    digest = hashlib.sha256(b"date,atm,amount\n")
    values = np.empty((len(days), len(sites)))
    for t, day in enumerate(days):
        for i, site in enumerate(sites):
            token = rows[day, site]
            digest.update(f"{day},{site},{token}\n".encode())
            values[t, i] = float(token)
    return Panel(days, sites, values, digest.hexdigest())
