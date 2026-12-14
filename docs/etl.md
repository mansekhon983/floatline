# From event files to daily demand

The historical study starts with daily observations. This separate synthetic workload tests what would happen upstream if each machine sent individual withdrawals. It also produces a complete 12-machine panel for the forecast pipeline. No historical observations are expanded into invented transactions.

## Reproduce locally

Run from the project root with Python 3.11+ and SQLite 3.30+.

```bash
pixi run python -m floatline.etl benchmark --work-dir build/scale
pixi run python -m floatline.etl aggregate build/scale/events.csv build/replay.csv
cmp build/scale/daily.csv build/replay.csv
pixi run python -m unittest discover -s tests -p test_etl.py -v
```

The benchmark replaces `events.csv`, `daily.csv`, `daily.sqlite` and `report.json` in its work directory. Use a dedicated directory. Each run rebuilds the whole snapshot so late events can invalidate previously seen IDs. An incremental implementation would need to retract previously published totals.

Install the project's model dependencies to train on the synthetic panel. The larger ETL benchmark needs roughly 1 GB for the raw events and database, plus temporary workspace.

```bash
pixi run python -m floatline run build/scale/daily.csv --out build/synthetic
pixi run python -m floatline.etl benchmark --work-dir build/scale120 --atms 120 --days 730 --seed 42
```

The default generator draws activity from office, retail and leisure weekday profiles. A shared daily shock, annual cycle, trend and twice-monthly paydays influence volume. Each machine has its own base rate and unit sizes. The amount has arbitrary units. These are test assumptions, so performance on this panel measures behavior under known structure.

## Event contract

Use one UTF-8 CSV file locally. Spark can also read a directory of CSV files. Every file needs the same header, one simple record per line, no embedded line breaks, blank lines or NUL bytes.

```csv
event_id,date,atm,amount
15,2024-02-29,A01,300000
16,2024-02-29,A01,500000
15,2024-02-29,A01,300000
```

| Field | Valid values |
| --- | --- |
| `event_id` | Globally unique positive integer of 1–18 digits. No leading zeros. |
| `date` | Machine-local business day in `YYYY-MM-DD` form, 1900–2099 inclusive. Resolve time zones before ingestion. |
| `atm` | Uppercase ASCII letter followed by up to 31 uppercase letters, digits, hyphens or underscores. |
| `amount` | 0–999,999,999 integer base units. No leading zeros except the single digit 0. |

Local processing rejects malformed CSV structure before replacing the daily file. Spark uses a fixed schema and fail-fast parser. Both engines validate fields as strings before numeric conversion and follow the same order of operations.

1. Count each invalid row and exclude it before matching IDs.
2. For IDs with a single valid payload, keep one record and count the rest as duplicates.
3. If any valid payloads for an ID disagree on date, machine or amount, exclude **all** its valid rows as conflicts. This includes any exact repeats in the disputed group.
4. Sum accepted amounts by date and machine with checked 64-bit integer arithmetic. A missing machine-day remains absent. A recorded zero survives.

The audit must satisfy `rows = accepted + invalid + duplicates + conflicts`. The example yields one daily row, `2024-02-29,A01,800000`, and one duplicate.

SQLite stages 25,000 rows at a time. A primary-key upsert retains one reference payload, a count and a sticky conflict flag per ID on disk. The `daily` table excludes those flagged IDs. For example, the following query against `daily.sqlite` counts disputed IDs and affected source rows.

```sql
SELECT count(*) AS disputed_ids, sum(copies) AS affected_rows
FROM events WHERE conflict = 1;
```

## Measured local runs

Both runs used an Intel Core i5-8600, Python 3.14.4, SQLite 3.46.1 and a memory-backed Linux filesystem (tmpfs). Both used seed 42 and 730 days starting 2022-01-01.

| Metric | 12 ATMs | 120 ATMs |
| --- | ---: | ---: |
| Raw rows | 1,576,370 | 15,611,444 |
| Accepted | 1,545,932 | 15,310,001 |
| Invalid | 8,936 | 88,497 |
| Duplicates | 15,306 | 151,584 |
| Conflicts | 6,196 | 61,362 |
| Daily output | 8,760 | 87,600 |
| Generation time | 0.921 s | 8.851 s |
| ETL time | 5.379 s | 54.265 s |
| Input rows/s | 293,050 | 287,689 |

ETL wall time includes SQLite ingestion, validation, deduplication, aggregation and CSV export. It excludes generation and final verification. These are single runs. Local storage, caching and CPU load affect repeat timings.

The generator replays every 101st event, adds a negative row every 173rd event and emits two disagreeing rows under a new ID every 499th event. It hashes the expected daily totals from clean draws before those extra rows can affect the ETL. The benchmark fails unless every audit count and the entire sorted CSV agree with this independent check. Both runs passed.

| Machines | Daily CSV SHA-256 |
| ---: | --- |
| 12 | `6cf231020c218c53c9987d49b309282d5228f38ac5cb958eb2465807fce30b20` |
| 120 | `ac761703c934bf8cbe41583b5920edad575c1a8f4d3ead55de62b85a278dd09e` |

## Distributed job

The `spark` Pixi environment pins the [Spark 3.5.8 runtime](https://spark.apache.org/docs/3.5.8/) with Java 17 and Python 3.11, the same setup the parity workflow uses. Run the following from Bash.

```bash
pixi run -e spark spark-test
pixi run -e spark spark-submit --master 'local[2]' floatline/spark_etl.py build/scale/events.csv build/parts
{
  printf 'date,atm,amount\n'
  awk 'FNR > 1' build/parts/part-*.csv | LC_ALL=C sort
} > build/spark-daily.csv
cmp build/scale/daily.csv build/spark-daily.csv
```

Choose a new output directory for each run. The local merge above is only for comparing the small daily panel. The forecast CLI reads a local directory of CSV parts directly via `python -m floatline run build/parts --out build/from-spark`. On a cluster, supply shared storage paths and use `--format parquet` for a downstream warehouse.

```bash
spark-submit --master yarn floatline/spark_etl.py \
  hdfs:///floatline/input/ hdfs:///floatline/daily-v1/ --format parquet
```

Spark groups by ID and compares the minimum and maximum payload structs. Equality proves that every valid copy agrees. Counts and extrema use constant aggregate state per ID. The second grouping sums accepted amounts by machine-day. Only a single audit row returns to Python. A single writer would serialize the output, so files stay partitioned.

On the 12-ATM workload (about 1.57M events, 45 MB), `spark-submit --master local[2]` reproduced `build/scale/daily.csv` byte for byte in 17.7 s wall time. The throughput numbers above cover SQLite alone. The [parity workflow](../.github/workflows/spark.yml) installs Spark, compares the two backends on a three-file fixture with cross-file replays, conflicts, invalid fields and a sum above 32-bit range, and fails on skipped tests.
