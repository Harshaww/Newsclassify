"""Fine-tune DistilBERT for multi-label article classification.

Every run logs params, per-epoch metrics, the state dict, the model config,
and the label list to MLflow. With MLFLOW_ARTIFACT_ROOT pointed at GCS those
artifacts land in the bucket rather than on local disk.

    python src/train.py --config config/config.yaml
    python src/train.py --config config/config.yaml --params-from-best
"""

import argparse
import json
import random

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.data.dataset import ArticleDataset, class_weights, load_split
from src.models.classifier import MultiLabelClassifier, load_tokenizer

BEST_PARAMS_FILE = "best_params.json"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def apply_best_params(cfg):
    try:
        with open(BEST_PARAMS_FILE) as f:
            best = json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"{BEST_PARAMS_FILE} not found. Run src/tune.py first.")

    cfg["training"]["lr"] = best["lr"]
    cfg["training"]["batch_size"] = best["batch_size"]
    cfg["model"]["dropout"] = best["dropout"]
    print(f"using tuned params: {best}")
    return cfg


def build_loaders(cfg, tokenizer, batch_size):
    max_length = cfg["data"]["max_length"]
    uri = cfg["data"]["processed_uri"]

    train_texts, train_labels = load_split(uri, "train")
    val_texts, val_labels = load_split(uri, "val")

    train_ds = ArticleDataset(train_texts, train_labels, tokenizer, max_length)
    val_ds = ArticleDataset(val_texts, val_labels, tokenizer, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, num_workers=2)
    return train_loader, val_loader, train_labels


@torch.no_grad()
def validate(model, loader, device, threshold=0.5):
    model.eval()
    probs, targets, losses = [], [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        out = model(input_ids, attention_mask, labels)
        losses.append(out["loss"].item())
        probs.append(torch.sigmoid(out["logits"]).cpu().numpy())
        targets.append(batch["labels"].numpy())

    probs = np.vstack(probs)
    targets = np.vstack(targets)
    preds = (probs >= threshold).astype(int)

    return {
        "val_loss": float(np.mean(losses)),
        "val_macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "val_micro_f1": float(f1_score(targets, preds, average="micro", zero_division=0)),
    }


def train(cfg, log_to_mlflow=True, trial_tag=None):
    set_seed(cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels = cfg["labels"]
    model_cfg, train_cfg = cfg["model"], cfg["training"]

    tokenizer = load_tokenizer(model_cfg["base_checkpoint"])
    train_loader, val_loader, train_labels = build_loaders(cfg, tokenizer, train_cfg["batch_size"])

    pos_weight = (
        class_weights(train_labels, cap=model_cfg["weight_cap"])
        if model_cfg["class_weighting"]
        else None
    )

    model = MultiLabelClassifier(
        base_checkpoint=model_cfg["base_checkpoint"],
        num_labels=len(labels),
        dropout=model_cfg["dropout"],
        pos_weight=pos_weight,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"]
    )
    total_steps = len(train_loader) * train_cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * train_cfg["warmup_ratio"]),
        num_training_steps=total_steps,
    )

    def run_training():
        best_macro_f1 = 0.0
        for epoch in range(train_cfg["epochs"]):
            model.train()
            running = 0.0

            for step, batch in enumerate(train_loader, start=1):
                out = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["labels"].to(device),
                )
                loss = out["loss"]

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["max_grad_norm"])
                optimizer.step()
                scheduler.step()

                running += loss.item()
                if log_to_mlflow and step % 100 == 0:
                    mlflow.log_metric("train_loss", running / 100, step=epoch * len(train_loader) + step)
                    running = 0.0

            metrics = validate(model, val_loader, device)
            best_macro_f1 = max(best_macro_f1, metrics["val_macro_f1"])
            if log_to_mlflow:
                mlflow.log_metrics(metrics, step=epoch)
            print(f"epoch {epoch}: {metrics}")

        return best_macro_f1

    if not log_to_mlflow:
        return run_training(), model

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    with mlflow.start_run(run_name=trial_tag, nested=trial_tag is not None) as run:
        mlflow.log_params(
            {
                "base_checkpoint": model_cfg["base_checkpoint"],
                "dropout": model_cfg["dropout"],
                "class_weighting": model_cfg["class_weighting"],
                "weight_cap": model_cfg["weight_cap"],
                "max_length": cfg["data"]["max_length"],
                "num_labels": len(labels),
                **{f"train_{k}": v for k, v in train_cfg.items()},
            }
        )

        best_macro_f1 = run_training()

        mlflow.log_dict({"labels": labels}, "labels.json")
        mlflow.log_dict(model.encoder.config.to_dict(), "encoder_config.json")
        mlflow.pytorch.log_model(
            model,
            artifact_path="model",
            registered_model_name=cfg["mlflow"]["registered_model"],
        )
        print(f"run_id={run.info.run_id} best_val_macro_f1={best_macro_f1:.4f}")
        return best_macro_f1, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--params-from-best", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.params_from_best:
        cfg = apply_best_params(cfg)
    train(cfg)


if __name__ == "__main__":
    main()
