"""Clean raw article text and build train/val/test splits.

Handles the parts that are painful in pandas at this volume: boilerplate
stripping, near-duplicate removal across syndicated copies, multi-hot label
encoding, and a time-ordered split so the test set is genuinely in the future.

    spark-submit --packages com.google.cloud.bigdataoss:gcs-connector:hadoop3-2.2.21 \
        src/ingest/spark_clean.py \
        --input gs://<YOUR_GCS_BUCKET>/raw/articles/ \
        --output gs://<YOUR_GCS_BUCKET>/processed/articles/
"""

import argparse

import yaml
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

BOILERPLATE = [
    r"(?i)\bsubscribe to our newsletter\b.*",
    r"(?i)\ball rights reserved\b.*",
    r"(?i)\bphoto credit:.*",
    r"(?i)\bfollow us on (twitter|facebook|instagram)\b.*",
    r"(?i)\breporting by [A-Z][a-z]+ [A-Z][a-z]+.*",
]


def build_spark():
    return (
        SparkSession.builder.appName("news-multilabel-clean")
        .config("spark.sql.shuffle.partitions", "400")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )


def strip_boilerplate(df):
    body = F.col("body")
    for pattern in BOILERPLATE:
        body = F.regexp_replace(body, pattern, " ")

    return (
        df.withColumn("body", body)
        .withColumn("body", F.regexp_replace("body", r"http\S+", " "))
        .withColumn("body", F.regexp_replace("body", r"\s+", " "))
        .withColumn("body", F.trim("body"))
    )


def drop_near_duplicates(df):
    """Syndicated copies share a title and lede. Keep the earliest publication."""
    fingerprint = F.sha2(
        F.concat_ws("|", F.lower(F.trim("title")), F.substring(F.lower("body"), 1, 300)), 256
    )
    ordered = Window.partitionBy("fingerprint").orderBy(F.col("published_at").asc())

    return (
        df.withColumn("fingerprint", fingerprint)
        .withColumn("rn", F.row_number().over(ordered))
        .filter(F.col("rn") == 1)
        .drop("rn", "fingerprint")
    )


def encode_labels(df, labels):
    """Multi-hot vector, one column position per domain."""
    encoded = df
    for i, label in enumerate(labels):
        encoded = encoded.withColumn(f"label_{i}", F.array_contains("domains", label).cast("int"))

    label_cols = [F.col(f"label_{i}") for i in range(len(labels))]
    return (
        encoded.withColumn("labels", F.array(*label_cols))
        .withColumn("label_count", sum(label_cols))
        .filter(F.col("label_count") > 0)
        .drop(*[f"label_{i}" for i in range(len(labels))])
    )


def time_ordered_split(df, val_fraction=0.1, test_fraction=0.1):
    """A random split leaks future vocabulary into training. Split by date."""
    quantiles = df.approxQuantile(
        "published_ts", [1 - val_fraction - test_fraction, 1 - test_fraction], 0.001
    )
    val_start, test_start = quantiles

    return df.withColumn(
        "split",
        F.when(F.col("published_ts") < val_start, F.lit("train"))
        .when(F.col("published_ts") < test_start, F.lit("val"))
        .otherwise(F.lit("test")),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    labels = cfg["labels"]

    spark = build_spark()
    raw = spark.read.parquet(args.input)

    cleaned = (
        raw.filter(F.col("body").isNotNull() & F.col("title").isNotNull())
        .transform(strip_boilerplate)
        .filter(F.length("body") >= cfg["data"]["min_body_chars"])
        .transform(drop_near_duplicates)
        .withColumn("text", F.concat_ws(" ", F.col("title"), F.col("body")))
        .withColumn("published_ts", F.col("published_at").cast("long"))
        .transform(lambda df: encode_labels(df, labels))
        .transform(time_ordered_split)
        .select("article_id", "text", "labels", "label_count", "source_name", "split")
    )

    cleaned.write.mode("overwrite").partitionBy("split").parquet(args.output)

    counts = cleaned.groupBy("split").count().collect()
    for row in counts:
        print(f"{row['split']:<6} {row['count']:>9,}")

    spark.stop()


if __name__ == "__main__":
    main()
