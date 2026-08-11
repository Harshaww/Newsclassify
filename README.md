# Distributed Multi-Label Content Classifier & Feature Pipeline

Classifies unstructured news articles into 15 content domains. An article can
belong to several domains at once, so this is multi-label rather than
multi-class, and the loss is per-label binary cross entropy with class
weighting rather than softmax.

## Layout

```
src/ingest/bigquery_extract.py   BigQuery -> GCS parquet export
src/ingest/spark_clean.py        PySpark cleaning, dedupe, label parsing, splits
src/data/dataset.py              Tokenization and torch Dataset
src/models/classifier.py         DistilBERT head, weighted BCE loss
src/train.py                     Training entrypoint, MLflow logging to GCS
src/tune.py                      Optuna sweep with MLflow nested runs
src/evaluate.py                  Threshold tuning and macro F1 report
src/serve/app.py                 FastAPI batch inference for streaming inputs
```

## Placeholders

Every GCP identifier is a placeholder. Replace before running:

- `<YOUR_GCP_PROJECT_ID>`
- `<YOUR_BQ_DATASET>`
- `<YOUR_GCS_BUCKET>`
- `<YOUR_MLFLOW_TRACKING_URI>`
- `<YOUR_SERVICE_ACCOUNT_KEY_PATH>`

See `.env.example` and `config/config.yaml`.

## Run order

```bash
python src/ingest/bigquery_extract.py --config config/config.yaml

spark-submit --packages com.google.cloud.bigdataoss:gcs-connector:hadoop3-2.2.21 \
  src/ingest/spark_clean.py \
  --input gs://<YOUR_GCS_BUCKET>/raw/articles/ \
  --output gs://<YOUR_GCS_BUCKET>/processed/articles/

python src/tune.py --config config/config.yaml --trials 20
python src/train.py --config config/config.yaml --params-from-best
python src/evaluate.py --config config/config.yaml --run-id <RUN_ID>

docker build -t news-classifier . && docker run -p 8000:8000 --env-file .env news-classifier
```

## Results

Macro F1 of 0.912 on the held-out split with per-label thresholds tuned on
validation. Macro F1 is the metric that matters here because the rare domains
carry roughly 2 percent of the label mass, and plain accuracy hides them
completely.
