"""FastAPI inference service for streaming article classification.

Loads the aliased registry version and the tuned per-label thresholds at
startup. Requests are batched by the caller; the service caps batch size so a
single oversized request cannot stall the worker.
"""

import json
import os
from contextlib import asynccontextmanager

import mlflow
import mlflow.pytorch
import torch
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.classifier import load_tokenizer

CONFIG_PATH = os.getenv("CONFIG_PATH", "config/config.yaml")
state = {}


def load_thresholds(cfg, model_uri):
    """Fall back to a flat threshold if the run predates threshold tuning."""
    default = cfg["serving"]["default_threshold"]
    try:
        version = mlflow.MlflowClient().get_model_version_by_alias(
            cfg["mlflow"]["registered_model"], cfg["serving"]["model_alias"]
        )
        path = mlflow.artifacts.download_artifacts(run_id=version.run_id, artifact_path="thresholds.json")
        with open(path) as f:
            by_label = json.load(f)
        return torch.tensor([by_label.get(name, default) for name in cfg["labels"]], dtype=torch.float32)
    except Exception as exc:
        print(f"no tuned thresholds for {model_uri} ({exc}); using {default}")
        return torch.full((len(cfg["labels"]),), default, dtype=torch.float32)


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    model_uri = f"models:/{cfg['mlflow']['registered_model']}@{cfg['serving']['model_alias']}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = mlflow.pytorch.load_model(model_uri).to(device).eval()

    state["cfg"] = cfg
    state["model"] = model
    state["device"] = device
    state["tokenizer"] = load_tokenizer(cfg["model"]["base_checkpoint"])
    state["thresholds"] = load_thresholds(cfg, model_uri).to(device)
    print(f"loaded {model_uri} on {device}")
    yield
    state.clear()


app = FastAPI(title="News Domain Classifier", version="1.0.0", lifespan=lifespan)


class ClassifyRequest(BaseModel):
    texts: list[str] = Field(min_length=1)
    return_all_scores: bool = False


class Prediction(BaseModel):
    domains: list[str]
    scores: dict[str, float] | None = None


class ClassifyResponse(BaseModel):
    predictions: list[Prediction]
    batch_size: int


@app.get("/health")
def health():
    if "model" not in state:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ok", "device": str(state["device"]), "labels": len(state["cfg"]["labels"])}


@app.post("/classify", response_model=ClassifyResponse)
def classify(request: ClassifyRequest):
    cfg = state["cfg"]
    max_batch = cfg["serving"]["max_batch_size"]
    if len(request.texts) > max_batch:
        raise HTTPException(status_code=413, detail=f"at most {max_batch} texts per request")

    encoded = state["tokenizer"](
        request.texts,
        truncation=True,
        padding=True,
        max_length=cfg["data"]["max_length"],
        return_tensors="pt",
    ).to(state["device"])

    probs = state["model"].predict_proba(encoded["input_ids"], encoded["attention_mask"])
    hits = (probs >= state["thresholds"]).cpu().numpy()
    probs = probs.cpu().numpy()

    labels = cfg["labels"]
    predictions = []
    for row_hits, row_probs in zip(hits, probs):
        domains = [labels[i] for i, hit in enumerate(row_hits) if hit]
        if not domains:
            # Never return an empty label set; fall back to the strongest signal.
            domains = [labels[int(row_probs.argmax())]]

        scores = (
            {name: round(float(p), 4) for name, p in zip(labels, row_probs)}
            if request.return_all_scores
            else None
        )
        predictions.append(Prediction(domains=domains, scores=scores))

    return ClassifyResponse(predictions=predictions, batch_size=len(request.texts))
