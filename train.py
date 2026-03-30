import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from model import ModelConfig, create_model
from preprocess import clean_text


DATA_PATH = os.path.join("dataset", "Resume.csv")
ARTIFACT_DIR = os.path.join("models", "distilbert_skill_extractor")
LABEL_ENCODER_PATH = os.path.join("models", "label_encoder.joblib")


def load_data() -> pd.DataFrame:
    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(f"Could not find dataset CSV at `{DATA_PATH}`.")

    df = pd.read_csv(DATA_PATH)
    needed = ["ID", "Resume_str", "Resume_html", "Category"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    df = df[["Resume_str", "Category"]].copy()
    df = df.rename(columns={"Resume_str": "text", "Category": "label"})

    df["text"] = df["text"].apply(clean_text)
    # Keep labels as-is (no stemming, no stopword removal).
    df["label"] = df["label"].astype(str)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    df = load_data()
    if args.max_samples and args.max_samples > 0:
        df = df.sample(n=min(args.max_samples, len(df)), random_state=args.seed).reset_index(drop=True)
        print(f"Subsampling to {len(df)} rows (max_samples={args.max_samples}).")

    # Encode labels for multi-class classification.
    label_encoder = LabelEncoder()
    df["label_id"] = label_encoder.fit_transform(df["label"])
    classes = list(label_encoder.classes_)
    num_labels = len(classes)
    print(f"Classes: {num_labels}")

    # Stratified split is nice, but it breaks when `--max_samples` makes
    # some classes too small. Fall back to a normal split in that case.
    try:
        train_df, eval_df = train_test_split(
            df,
            test_size=0.2,
            random_state=args.seed,
            stratify=df["label_id"],
        )
    except ValueError as e:
        print(f"Stratified split failed ({e}). Using non-stratified split.")
        train_df, eval_df = train_test_split(
            df,
            test_size=0.2,
            random_state=args.seed,
        )

    tokenizer = AutoTokenizer.from_pretrained(ModelConfig().model_name, use_fast=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_ds = Dataset.from_dict(
        {"text": train_df["text"].tolist(), "labels": train_df["label_id"].tolist()}
    )
    eval_ds = Dataset.from_dict(
        {"text": eval_df["text"].tolist(), "labels": eval_df["label_id"].tolist()}
    )

    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
        )

    # Remove the raw text column; Trainer should only see model inputs + labels.
    train_ds = train_ds.map(tokenize_batch, batched=True, remove_columns=["text"])
    eval_ds = eval_ds.map(tokenize_batch, batched=True, remove_columns=["text"])

    id2label = {i: c for i, c in enumerate(classes)}
    label2id = {c: i for i, c in enumerate(classes)}

    model = create_model(
        model_cfg=ModelConfig(),
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        logits = np.asarray(logits)
        labels = np.asarray(labels)
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, preds)
        return {"accuracy": acc}

    training_args = TrainingArguments(
    output_dir=os.path.join("models", "_training_output"),
    num_train_epochs=args.epochs,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    logging_steps=25,
    evaluation_strategy="epoch",
    logging_strategy="epoch",
    save_strategy="no",
    report_to="none",
    seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()
    trainer.save_state()
    metrics = trainer.evaluate()
    print("Eval metrics:", metrics)

    os.makedirs("models", exist_ok=True)
    model.save_pretrained(ARTIFACT_DIR)
    tokenizer.save_pretrained(ARTIFACT_DIR)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)

    with open(os.path.join(ARTIFACT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": ModelConfig().model_name,
                "num_labels": num_labels,
                "epochs": args.epochs,
                "max_length": args.max_length,
                "classes": classes,
            },
            f,
            indent=2,
        )

    print(f"Saved model to `{ARTIFACT_DIR}`")
    print(f"Saved label encoder to `{LABEL_ENCODER_PATH}`")


if __name__ == "__main__":
    main()

