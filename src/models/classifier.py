"""DistilBERT multi-label classifier.

Sigmoid per label rather than softmax over labels, since an article can be
both business and technology. The loss carries per-label pos_weight to offset
the class imbalance.
"""

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer


class MultiLabelClassifier(nn.Module):
    def __init__(self, base_checkpoint, num_labels, dropout=0.2, pos_weight=None):
        super().__init__()
        self.base_checkpoint = base_checkpoint
        self.num_labels = num_labels

        config = AutoConfig.from_pretrained(base_checkpoint)
        self.encoder = AutoModel.from_pretrained(base_checkpoint, config=config)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.hidden_size, num_labels)

        self.register_buffer(
            "pos_weight",
            pos_weight if pos_weight is not None else torch.ones(num_labels),
        )
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask, labels=None):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # DistilBERT has no pooler, so mean-pool over real tokens.
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        logits = self.classifier(self.dropout(pooled))

        loss = None
        if labels is not None:
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
            loss = loss_fn(logits, labels)

        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def predict_proba(self, input_ids, attention_mask):
        self.eval()
        return torch.sigmoid(self(input_ids, attention_mask)["logits"])


def load_tokenizer(base_checkpoint):
    return AutoTokenizer.from_pretrained(base_checkpoint)
