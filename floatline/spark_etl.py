"""Run the withdrawal ETL on Spark using built-in expressions and two shuffles.

    spark-submit floatline/spark_etl.py events.csv daily_parts
"""

import argparse
import json


def aggregate(spark, source: str, output: str, *, format: str = "csv") -> dict[str, int]:
    """Write partitioned daily data to a new directory. Only the audit reaches Python."""
    from pyspark.sql import functions as F

    if format not in ("csv", "parquet"):
        raise ValueError("Use csv or parquet")
    session = spark.newSession()
    session.conf.set("spark.sql.ansi.enabled", "true")  # Never wrap overflowing sums
    session.conf.set("spark.sql.caseSensitive", "true")
    session.conf.set("spark.sql.csv.parser.columnPruning.enabled", "false")
    raw = (
        session.read.schema("event_id STRING, date STRING, atm STRING, amount STRING")
        .options(header="true", enforceSchema="false", mode="FAILFAST")
        .csv(source)
    )
    valid = (
        F.col("event_id").rlike(r"\A[1-9][0-9]{0,17}\z")
        & F.col("date").rlike(r"\A(?:19|20)[0-9]{2}-[0-9]{2}-[0-9]{2}\z")
        & F.expr("try_cast(`date` AS DATE) IS NOT NULL")
        & F.col("atm").rlike(r"\A[A-Z][A-Z0-9_-]{0,31}\z")
        & F.col("amount").rlike(r"\A(?:0|[1-9][0-9]{0,8})\z")
    )
    # Invalid rows share one null key. Min/max plus a count are mergeable, with
    # constant state per ID even for a heavily replayed transaction.
    groups = (
        raw.select(
            F.when(valid, F.col("event_id")).alias("id"),
            F.struct("date", "atm", "amount").alias("payload"),
        )
        .groupBy("id")
        .agg(F.min("payload").alias("lo"), F.max("payload").alias("hi"),
             F.count("*").alias("copies"))
        .persist()
    )
    try:
        valid_id = F.col("id").isNotNull()
        same = F.col("lo") == F.col("hi")
        keep = valid_id & same
        n = F.col("copies")

        def total(expr):
            return F.coalesce(F.sum(expr), F.lit(0))

        audit = groups.agg(
            total(n).alias("rows"),
            total(F.when(keep, 1)).alias("accepted"),
            total(F.when(~valid_id, n)).alias("invalid"),
            total(F.when(keep, n - 1)).alias("duplicates"),
            total(F.when(valid_id & ~same, n)).alias("conflicts"),
        ).first().asDict()
        daily = (
            groups.filter(keep).select("lo.*").groupBy("date", "atm")
            .agg(F.sum(F.col("amount").cast("long")).alias("amount"))
            .sortWithinPartitions("date", "atm")
        )
        daily.write.format(format).option("header", "true").mode("error").save(output)
        return audit
    finally:
        groups.unpersist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Event CSV path or directory, including HDFS URLs")
    parser.add_argument("output", help="New distributed output directory")
    parser.add_argument("--format", choices=("csv", "parquet"), default="csv")
    args = parser.parse_args()

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.appName("Floatline daily withdrawals").getOrCreate()
    try:
        result = aggregate(spark, args.input, args.output, format=args.format)
        print(json.dumps(result, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
