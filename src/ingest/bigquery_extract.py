"""Export raw articles from BigQuery to GCS as parquet.

The export runs inside BigQuery rather than pulling rows through the client,
so the volume never touches this machine. Spark reads the resulting parquet
shards directly from GCS.

    python src/ingest/bigquery_extract.py --config config/config.yaml
"""

import argparse

import yaml
from google.cloud import bigquery

EXTRACT_SQL = """
EXPORT DATA OPTIONS (
  uri = '{destination}/part-*.parquet',
  format = 'PARQUET',
  compression = 'SNAPPY',
  overwrite = true
) AS
SELECT
  article_id,
  title,
  body,
  source_name,
  published_at,
  domains
FROM `{source_table}`
WHERE published_at >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL {lookback_days} DAY)
  AND body IS NOT NULL
  AND CHAR_LENGTH(body) >= {min_body_chars}
  AND ARRAY_LENGTH(domains) > 0
"""


def run_export(cfg):
    gcp, data = cfg["gcp"], cfg["data"]
    destination = f"gs://{gcp['gcs_bucket']}/{gcp['raw_prefix'].strip('/')}"

    query = EXTRACT_SQL.format(
        destination=destination,
        source_table=gcp["bq_source_table"],
        lookback_days=data["lookback_days"],
        min_body_chars=data["min_body_chars"],
    )

    client = bigquery.Client(project=gcp["project_id"])
    job = client.query(query)
    job.result()

    print(f"exported to {destination}")
    print(f"bytes processed: {job.total_bytes_processed:,}")
    return destination


def label_distribution(cfg):
    """Label counts drive the class weights, so pull them at extract time."""
    gcp, data = cfg["gcp"], cfg["data"]
    sql = f"""
    SELECT domain, COUNT(*) AS n
    FROM `{gcp['bq_source_table']}`, UNNEST(domains) AS domain
    WHERE published_at >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL {data['lookback_days']} DAY)
    GROUP BY domain
    ORDER BY n DESC
    """
    client = bigquery.Client(project=gcp["project_id"])
    return {row["domain"]: row["n"] for row in client.query(sql).result()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--skip-distribution", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_export(cfg)

    if not args.skip_distribution:
        counts = label_distribution(cfg)
        total = sum(counts.values())
        print("\nlabel distribution:")
        for domain, n in counts.items():
            print(f"  {domain:<18} {n:>9,}  {n / total:>6.2%}")


if __name__ == "__main__":
    main()
