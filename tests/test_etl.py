import csv
import importlib.util
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from floatline import etl

HEADER = "event_id,date,atm,amount\n"
MIXED = [
    "1,2024-02-29,A01,7",
    "2,2024-02-29,A01,12",
    "3,2024-02-29,B-2,0",
    "4,2024-03-01,B-2,20",
    "1,2024-02-29,A01,7",   # exact replay
    "2,2024-02-29,A01,-2",  # invalid, no effect on the valid payload
    "5,2024-02-29,A01,1",
    "5,2024-03-01,A01,1",   # entire ID now conflicts
    "5,2024-02-29,A01,1",
    "6,2024-02-29,A01,42",
    "6,2024-02-29,A02,42",
    "7,2024-02-29,B-2,1",
    "7,2024-02-29,B-2,2",
]
INVALID = [
    "0,2024-02-29,A01,4", "01,2024-02-29,A01,4",
    "1000000000000000000,2024-02-29,A01,4",
    "9,2023-02-29,A01,4", "9,2024-4-01,A01,4", "9,2100-01-01,A01,4",
    "9,2024-02-29,1A,4", "9,2024-02-29,,4", "9,2024-02-29,a,4",
    "9,2024-02-29,A01,05", "9,2024-02-29,A01,1e4", "9,2024-02-29,A01,1000000000",
    "9,2024-02-29,A01, 5", "9,2024-02-29,A01,",
]
LARGE = [f"{i},2025-01-01,ATM_1,999999999" for i in range(10, 13)]
EXPECTED = (
    "date,atm,amount\n"
    "2024-02-29,A01,19\n"
    "2024-02-29,B-2,0\n"
    "2024-03-01,B-2,20\n"
)


class EventsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "events.csv"
        self.output = self.root / "daily.csv"

    def write(self, rows):
        self.source.write_text(HEADER + "".join(row + "\n" for row in rows))

    def test_dedup_is_global_and_order_independent(self):
        for order in (MIXED, reversed(MIXED)):
            self.write(order)
            with patch.object(etl, "BATCH_SIZE", 2):
                audit = etl.aggregate(self.source, self.output)
            self.assertEqual(audit, dict(rows=13, accepted=4, invalid=1, duplicates=1, conflicts=7))
            self.assertEqual(self.output.read_text(), EXPECTED)

    def test_invalid_and_empty_tapes(self):
        for rows in (INVALID, []):
            self.write(rows)
            audit = etl.aggregate(self.source, self.output)
            self.assertEqual(audit, dict(rows=len(rows), invalid=len(rows),
                                         accepted=0, duplicates=0, conflicts=0))
            self.assertEqual(self.output.read_text(), "date,atm,amount\n")

    def test_large_sums_are_exact(self):
        self.write(LARGE)
        etl.aggregate(self.source, self.output)
        self.assertEqual(self.output.read_text(), "date,atm,amount\n2025-01-01,ATM_1,2999999997\n")

    def test_bad_structure_keeps_previous_snapshot(self):
        self.output.write_text(EXPECTED)
        for bad in ["id,date,atm,amount\n", HEADER + "1,a,b\n", HEADER + "1,a,b,3\0\n"]:
            self.source.write_text(bad)
            with self.assertRaises(ValueError):
                etl.aggregate(self.source, self.output)
            self.assertEqual(self.output.read_text(), EXPECTED)

    def test_benchmark_is_reproducible_and_auditable(self):
        run = etl.benchmark(self.root, days=12, atms=3)
        with closing(sqlite3.connect(self.root / "daily.sqlite")) as db:
            records = db.execute("SELECT count(*) FROM daily").fetchone()[0]
            self.assertEqual(records, 36)
        self.assertGreater(run["audit"]["conflicts"], 0)
        repeat = etl.benchmark(self.root, days=12, atms=3)
        self.assertEqual(run["audit"], repeat["audit"])
        self.assertEqual(run["daily_sha256"], repeat["daily_sha256"])

    @unittest.skipUnless(importlib.util.find_spec("pyspark"), "optional PySpark not installed")
    def test_spark_matches_sqlite(self):
        from pyspark.sql import SparkSession
        from floatline import spark_etl

        tape = MIXED + INVALID + LARGE
        self.write(tape)
        expected = etl.aggregate(self.source, self.output)
        # The replay and conflicting payloads can arrive in different files.
        shards = self.root / "shards"
        shards.mkdir()
        for index in range(3):
            (shards / f"{index}.csv").write_text(HEADER + "\n".join(tape[index::3]) + "\n")
        spark = (SparkSession.builder.master("local[2]").appName("floatline-parity")
                 .config("spark.ui.enabled", "false")
                 .config("spark.sql.shuffle.partitions", "2").getOrCreate())
        self.addCleanup(spark.stop)
        parts = self.root / "parts"
        actual = spark_etl.aggregate(spark, str(shards), str(parts))
        self.assertEqual(actual, expected)
        rows = []
        for path in parts.glob("part-*.csv"):
            with path.open() as stream:
                reader = csv.reader(stream)
                self.assertEqual(next(reader), list(etl.DAILY_COLUMNS))
                rows.extend(reader)
        with self.output.open() as stream:
            reader = csv.reader(stream)
            next(reader)
            self.assertEqual(sorted(rows), list(reader))


if __name__ == "__main__":
    unittest.main()
