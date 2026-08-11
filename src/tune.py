"""Optuna sweep over learning rate, batch size, and dropout.

Each trial runs as a nested MLflow run under one parent, so the whole sweep
reads as a single experiment entry rather than twenty loose runs. Trials use a
shortened epoch budget; the winning config is then trained to full length by
src/train.py --params-from-best.

    python src/tune.py --config config/config.yaml --trials 20
"""

import argparse
import copy
import json

import mlflow
import optuna
import yaml
from optuna.pruners import MedianPruner

from src.train import BEST_PARAMS_FILE, train

STUDY_STORAGE = "sqlite:///optuna.db"


def build_objective(base_cfg):
    tuning = base_cfg["tuning"]

    def objective(trial):
        cfg = copy.deepcopy(base_cfg)
        lr = trial.suggest_float("lr", *tuning["lr_range"], log=True)
        batch_size = trial.suggest_categorical("batch_size", tuning["batch_sizes"])
        dropout = trial.suggest_float("dropout", *tuning["dropout_range"])

        cfg["training"]["lr"] = lr
        cfg["training"]["batch_size"] = batch_size
        cfg["training"]["epochs"] = tuning["epochs_per_trial"]
        cfg["model"]["dropout"] = dropout

        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params({"lr": lr, "batch_size": batch_size, "dropout": dropout})
            macro_f1, _ = train(cfg, log_to_mlflow=False)
            mlflow.log_metric("val_macro_f1", macro_f1)

        trial.report(macro_f1, step=tuning["epochs_per_trial"])
        return macro_f1

    return objective


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--study-name", default="news-multilabel-sweep")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    n_trials = args.trials or cfg["tuning"]["trials"]

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    study = optuna.create_study(
        study_name=args.study_name,
        storage=STUDY_STORAGE,
        direction="maximize",
        pruner=MedianPruner(n_startup_trials=5),
        load_if_exists=True,
    )

    with mlflow.start_run(run_name=f"sweep-{args.study_name}"):
        mlflow.log_params({"n_trials": n_trials, "pruner": "median"})
        study.optimize(build_objective(cfg), n_trials=n_trials)

        mlflow.log_metric("best_val_macro_f1", study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

    with open(BEST_PARAMS_FILE, "w") as f:
        json.dump(study.best_params, f, indent=2)

    print(f"best val macro F1: {study.best_value:.4f}")
    print(f"best params: {study.best_params}")
    print(f"wrote {BEST_PARAMS_FILE}")


if __name__ == "__main__":
    main()
