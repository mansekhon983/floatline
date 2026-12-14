"""Stream withdrawal events into an audited SQLite daily demand table.

Run `python -m floatline.etl benchmark --work-dir build/scale` for a self-checking
synthetic workload. No customer records or third-party packages are needed.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import sqlite3
import tempfile
import time
from contextlib import closing
from datetime import date, timedelta
from itertools import islice
from pathlib import Path

EVENT_COLUMNS = ("event_id", "date", "atm", "amount")
DAILY_COLUMNS = ("date", "atm", "amount")
BATCH_SIZE = 25_000

# Keep raw fields as text. SQLite's integer affinity would accept "5.0" and "5e0".
SCHEMA = """
CREATE TEMP TABLE batch(event_id TEXT, date TEXT, atm TEXT, amount TEXT);
CREATE TABLE events(
    event_id INTEGER PRIMARY KEY,
    date TEXT NOT NULL,
    atm TEXT NOT NULL,
    amount INTEGER NOT NULL,
    copies INTEGER NOT NULL DEFAULT 1,
    conflict INTEGER NOT NULL DEFAULT 0
);
"""

# The first valid payload is retained solely as a comparison key. Once an ID
# has two different valid payloads, no version of it reaches the daily table.
MERGE = """
INSERT INTO events(event_id, date, atm, amount)
SELECT event_id, date, atm, amount FROM batch
WHERE length(event_id) BETWEEN 1 AND 18
  AND event_id NOT GLOB '*[^0-9]*' AND event_id NOT LIKE '0%'
  AND date BETWEEN '1900-01-01' AND '2099-12-31'
  AND date = date(date, '+0 days')
  AND length(atm) BETWEEN 1 AND 32 AND atm GLOB '[A-Z]*'
  AND atm NOT GLOB '*[^A-Z0-9_-]*'
  AND length(amount) BETWEEN 1 AND 9 AND amount NOT GLOB '*[^0-9]*'
  AND (amount = '0' OR amount NOT LIKE '0%')
ON CONFLICT(event_id) DO UPDATE SET
    copies = copies + 1,
    conflict = conflict OR (events.date, events.atm, events.amount)
                          <> (excluded.date, excluded.atm, excluded.amount)
"""

AUDIT = """
SELECT coalesce(sum(copies), 0),
       count(*) FILTER (WHERE NOT conflict),
       coalesce(sum(copies - 1) FILTER (WHERE NOT conflict), 0),
       coalesce(sum(copies) FILTER (WHERE conflict), 0)
FROM events
"""


def _load(db: sqlite3.Connection, source: Path) -> dict[str, int]:
    db.executescript(SCHEMA)
    rows = 0
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != EVENT_COLUMNS:
            raise ValueError(f"Expected CSV header {','.join(EVENT_COLUMNS)}")
        while batch := list(islice(reader, BATCH_SIZE)):
            for row in batch:
                rows += 1
                if len(row) != 4 or any("\0" in field for field in row):
                    raise ValueError(f"Malformed input record {rows}")
            db.executemany("INSERT INTO batch VALUES (?, ?, ?, ?)", batch)
            db.execute(MERGE)
            db.execute("DELETE FROM batch")

    valid, accepted, duplicates, conflicts = db.execute(AUDIT).fetchone()
    db.execute("""
        CREATE TABLE daily AS
        SELECT date, atm, sum(amount) AS amount
        FROM events WHERE NOT conflict
        GROUP BY date, atm
    """)
    return dict(rows=rows, accepted=accepted, invalid=rows - valid,
                duplicates=duplicates, conflicts=conflicts)


def aggregate(source: Path, output: Path, *, keep_db: bool = False) -> dict[str, int]:
    """Rebuild a snapshot. Bad CSV structure aborts before replacing the output."""
    database = output.with_suffix(".sqlite")
    if source.resolve() == output.resolve() or (
        keep_db and database.resolve() in {source.resolve(), output.resolve()}
    ):
        raise ValueError("Input, output and database paths must be distinct")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "daily.sqlite"
        snapshot = Path(tmp) / "daily.csv"
        with closing(sqlite3.connect(path)) as db:
            with db:
                audit = _load(db, source)
            with snapshot.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(DAILY_COLUMNS)
                writer.writerows(db.execute("SELECT * FROM daily ORDER BY date, atm"))
        if keep_db:
            path.replace(database)
        snapshot.replace(output)
    return audit


# Office, retail and leisure sites have different weekly demand profiles.
WEEK = (
    (1.12, 1.07, 1.08, 1.12, 1.28, 0.60, 0.42),
    (0.86, 0.88, 0.93, 1.03, 1.10, 1.40, 1.06),
    (0.72, 0.79, 0.90, 1.04, 1.16, 1.50, 1.36),
)


def generate(path: Path, days: int, atms: int, seed: int) -> tuple[dict[str, int], str]:
    """Write a synthetic tape plus a checksum of the clean, pre-corruption panel."""
    first = date(2022, 1, 1)
    if not 1 <= days <= (date(2100, 1, 1) - first).days or not 1 <= atms <= 99_999:
        raise ValueError("Use dates through 2099 and between 1 and 99999 ATMs")
    rng = random.Random(seed)
    checksum = hashlib.sha256(b"date,atm,amount\n")
    n = 0
    width = max(2, len(str(atms)))
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write(",".join(EVENT_COLUMNS) + "\n")
        for offset in range(days):
            day = first + timedelta(days=offset)
            stamp = day.isoformat()
            payday = day.day in {1, 2, 15, 16}
            season = 1 + 0.12 * math.sin(math.tau * offset / 365.25)
            shared = season * (1 + offset * 0.0001) * rng.lognormvariate(0, 0.055)
            for i in range(atms):
                atm = f"A{i + 1:0{width}d}"
                weekly = WEEK[i % len(WEEK)][day.weekday()]
                rate = (115 + i * 53 % 85) * weekly * shared
                if payday:
                    rate *= 1.20 + 0.10 * (i % 4)
                count = max(1, round(rate * rng.lognormvariate(0, 0.12)))
                unit = 50_000 + 25_000 * (i % 4)
                total = 0
                for _ in range(count):
                    n += 1
                    amount = unit * rng.randint(1, 12)
                    total += amount
                    row = f"{2 * n},{stamp},{atm},{amount}\n"
                    stream.write(row)
                    if n % 101 == 0:   # Exact replay
                        stream.write(row)
                    if n % 173 == 0:   # Invalid, even though its ID exists
                        stream.write(f"{2 * n},{stamp},{atm},-1\n")
                    if n % 499 == 0:   # New ID with contradictory payloads
                        key = f"{2 * n + 1},{stamp},{atm},"
                        stream.write(f"{key}{amount}\n{key}{amount + unit}\n")
                checksum.update(f"{stamp},{atm},{total}\n".encode())
    duplicates, invalid, conflicts = n // 101, n // 173, 2 * (n // 499)
    return dict(rows=n + duplicates + invalid + conflicts, accepted=n, invalid=invalid,
                duplicates=duplicates, conflicts=conflicts), checksum.hexdigest()


def benchmark(work_dir: Path, days: int = 730, atms: int = 12, seed: int = 42) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    source, output = work_dir / "events.csv", work_dir / "daily.csv"
    start = time.perf_counter()
    expected, digest = generate(source, days, atms, seed)
    generated = time.perf_counter()
    audit = aggregate(source, output, keep_db=True)
    elapsed = time.perf_counter() - generated
    with output.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if audit != expected or digest != actual:
        raise RuntimeError("ETL audit or panel differs from clean generator totals")
    report = {
        "days": days, "atms": atms, "seed": seed, "audit": audit,
        "daily_sha256": digest, "generate_seconds": round(generated - start, 3),
        "etl_seconds": round(elapsed, 3), "rows_per_second": round(audit["rows"] / elapsed),
        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
    }
    (work_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="job", required=True)
    bench = commands.add_parser("benchmark", help="Generate, aggregate and verify a synthetic tape")
    bench.add_argument("--work-dir", type=Path, default=Path("build/scale"))
    bench.add_argument("--days", type=int, default=730)
    bench.add_argument("--atms", type=int, default=12)
    bench.add_argument("--seed", type=int, default=42)
    run = commands.add_parser("aggregate", help="Aggregate an event CSV into daily demand")
    run.add_argument("input", type=Path)
    run.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.job == "benchmark":
        result = benchmark(args.work_dir, args.days, args.atms, args.seed)
    else:
        result = aggregate(args.input, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
