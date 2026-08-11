"""Tokenization and dataset for multi-label article classification.

Tokenizing up front and caching the ids costs memory but removes the tokenizer
from the training loop entirely, which matters when sweeping dozens of Optuna
trials over the same corpus.
"""

import numpy as np
import pyarrow.dataset as ds
import torch
from torch.utils.data import Dataset


def load_split(processed_uri, split, columns=("text", "labels")):
    dataset = ds.dataset(processed_uri, format="parquet", partitioning="hive")
    table = dataset.to_table(columns=list(columns), filter=ds.field("split") == split)
    texts = table["text"].to_pylist()
    labels = np.array(table["labels"].to_pylist(), dtype=np.float32)
    return texts, labels


class ArticleDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=256, batch_tokenize=1000):
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.float32))

        input_ids, attention_mask = [], []
        for start in range(0, len(texts), batch_tokenize):
            chunk = texts[start : start + batch_tokenize]
            encoded = tokenizer(
                chunk,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids.append(encoded["input_ids"])
            attention_mask.append(encoded["attention_mask"])

        self.input_ids = torch.cat(input_ids)
        self.attention_mask = torch.cat(attention_mask)

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, i):
        return {
            "input_ids": self.input_ids[i],
            "attention_mask": self.attention_mask[i],
            "labels": self.labels[i],
        }


def class_weights(labels, cap=10.0):
    """Per-label pos_weight for BCEWithLogitsLoss.

    Ratio of negatives to positives per label, capped so the rarest domains do
    not swamp the gradient. Without the cap the tail labels sit near a 400:1
    ratio and the model starts predicting them everywhere.
    """
    labels = np.asarray(labels, dtype=np.float32)
    positives = labels.sum(axis=0)
    negatives = labels.shape[0] - positives

    weights = np.divide(
        negatives,
        positives,
        out=np.ones_like(positives, dtype=np.float32),
        where=positives > 0,
    )
    return torch.tensor(np.clip(weights, 1.0, cap), dtype=torch.float32)
