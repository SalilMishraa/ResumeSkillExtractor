from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


@dataclass(frozen=True)
class ModelConfig:
    model_name: str = "distilbert-base-uncased"


def load_tokenizer(model_cfg: ModelConfig) -> AutoTokenizer:
    return AutoTokenizer.from_pretrained(model_cfg.model_name, use_fast=True)


def create_model(
    model_cfg: ModelConfig,
    num_labels: int,
    id2label: Dict[int, str],
    label2id: Dict[str, int],
):
    # Use AutoModel so we can load DistilBERT configuration cleanly.
    return AutoModelForSequenceClassification.from_pretrained(
        model_cfg.model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

