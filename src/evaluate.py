"""Evaluate a trained classifier and tune per-label decision thresholds.

A single global 0.5 cutoff underperforms on the rare domains. Sweeping a
threshold per label on validation and reusing it at inference is where most of
the macro F1 comes from.

    python src/evaluate.py --config config/config.yaml --run-id <RUN_ID>
"""

import argparse

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader

THRESHOLD_GRID = np.arange(0.05, 0.96, 0.05)


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    probs, targets = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        probs.append(model.predict_proba(input_ids, attention_mask).cpu().numpy())
        targets.append(batch["labels"].numpy())
    return np.vstack(probs), np.vstack(targets)


def tune_thresholds(probs, targets):
    """Pick the threshold that maximizes F1 for each label independently."""
    thresholds = np.full(targets.shape[1], 0.5, dtype=np.float32)

    for label_idx in range(targets.shape[1]):
        y = targets[:, label_idx]
        if y.sum() == 0:
            continue

        best_f1, best_t = 0.0, 0.5
        for t in THRESHOLD_GRID:
            f1 = f1_score(y, (probs[:, label_idx] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thresholds[label_idx] = best_t

    return thresholds


def score(probs, targets, thresholds, label_names):
    preds = (probs >= thresholds).astype(int)
    report = classification_report(
        targets, preds, target_names=label_names, zero_division=0, output_dict=True
    )
    return {
        "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(targets, preds, average="micro", zero_division=0)),
        "per_label": {name: report[name] for name in label_names},
    }


def main():
    import mlflow
    import mlflow.pytorch
    import yaml

    from src.data.dataset import ArticleDataset, load_split
    from src.models.classifier import load_tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    model = mlflow.pytorch.load_model(f"runs:/{args.run_id}/model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    tokenizer = load_tokenizer(cfg["model"]["base_checkpoint"])
    max_length = cfg["data"]["max_length"]

    val_texts, val_labels = load_split(cfg["data"]["processed_uri"], "val")
    test_texts, test_labels = load_split(cfg["data"]["processed_uri"], "test")

    val_loader = DataLoader(ArticleDataset(val_texts, val_labels, tokenizer, max_length), batch_size=64)
    test_loader = DataLoader(ArticleDataset(test_texts, test_labels, tokenizer, max_length), batch_size=64)

    val_probs, val_targets = collect_predictions(model, val_loader, device)
    thresholds = tune_thresholds(val_probs, val_targets)

    test_probs, test_targets = collect_predictions(model, test_loader, device)
    results = score(test_probs, test_targets, thresholds, cfg["labels"])

    print(f"test macro F1: {results['macro_f1']:.4f}")
    print(f"test micro F1: {results['micro_f1']:.4f}\n")
    for name, row in results["per_label"].items():
        print(f"  {name:<18} f1={row['f1-score']:.3f}  support={int(row['support'])}")

    with mlflow.start_run(run_id=args.run_id):
        mlflow.log_metrics({"test_macro_f1": results["macro_f1"], "test_micro_f1": results["micro_f1"]})
        mlflow.log_dict(
            {name: float(t) for name, t in zip(cfg["labels"], thresholds)}, "thresholds.json"
        )


if __name__ == "__main__":
    main()
