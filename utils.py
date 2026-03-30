from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import pdfplumber
import torch

from preprocess import clean_text


def load_label_encoder(path: str):
    return joblib.load(path)


def save_artifacts(
    model_dir: str,
    tokenizer: Any,
    model: Any,
    label_encoder: Any,
    label_encoder_path: str,
    extra_meta: Optional[Dict[str, Any]] = None,
):
    os.makedirs(model_dir, exist_ok=True)
    tokenizer.save_pretrained(model_dir)
    model.save_pretrained(model_dir)
    joblib.dump(label_encoder, label_encoder_path)

    if extra_meta:
        import json

        with open(os.path.join(model_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(extra_meta, f, indent=2)


def extract_text_from_upload(file_bytes: bytes, filename: str) -> str:
    lower = (filename or "").lower()
    if lower.endswith(".pdf"):
        return _extract_text_from_pdf(file_bytes)
    if lower.endswith(".txt"):
        return _decode_text(file_bytes)
    # Best-effort for other names (streamlit sometimes gives generic mime)
    return _decode_text(file_bytes)


def _decode_text(file_bytes: bytes) -> str:
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return clean_text(file_bytes.decode(enc))
        except Exception:
            continue
    return clean_text(file_bytes.decode("utf-8", errors="ignore"))


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    # pdfplumber expects a file-like object
    import io

    data = io.BytesIO(file_bytes)
    texts: List[str] = []
    with pdfplumber.open(data) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            texts.append(page_text)

    return clean_text("\n".join(texts))


@torch.inference_mode()
def predict_proba(model: Any, tokenizer: Any, text: str, device: str) -> Tuple[List[float], int]:
    model.eval()
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = model(**inputs)
    logits = outputs.logits
    probs = torch.softmax(logits, dim=-1).squeeze(0)
    proba_list = probs.detach().cpu().tolist()
    pred_idx = int(torch.argmax(probs).item())
    return proba_list, pred_idx

