import os

import streamlit as st
import torch

from skills import extract_skills, missing_skills
from utils import extract_text_from_upload, load_label_encoder, predict_proba


APP_TITLE = "AI Resume Analyzer"
ARTIFACT_DIR = os.path.join("models", "distilbert_skill_extractor")
LABEL_ENCODER_PATH = os.path.join("models", "label_encoder.joblib")


@st.cache_resource
def load_artifacts():
    if not os.path.isdir(ARTIFACT_DIR):
        return None

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ARTIFACT_DIR, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(ARTIFACT_DIR)
    label_encoder = load_label_encoder(LABEL_ENCODER_PATH)

    return tokenizer, model, label_encoder


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)

    uploaded = st.file_uploader("Upload a resume (PDF or TXT)", type=["pdf", "txt"])

    analyze = st.button("Analyze", type="primary", disabled=uploaded is None)

    if analyze:
        artifacts = load_artifacts()
        if artifacts is None:
            st.error(
                "Model artifacts not found. Run `python train.py` first, then restart the app."
            )
            return

        tokenizer, model, label_encoder = artifacts
        device = _pick_device()
        model.to(device)

        with st.spinner("Extracting text and running prediction..."):
            file_bytes = uploaded.getvalue()
            filename = uploaded.name or "resume"
            text = extract_text_from_upload(file_bytes, filename)

            proba_list, pred_idx = predict_proba(
                model=model, tokenizer=tokenizer, text=text, device=device
            )
            pred_label = label_encoder.inverse_transform([pred_idx])[0]
            confidence = float(proba_list[pred_idx])

            extracted = extract_skills(text)
            missing = missing_skills(pred_label, extracted)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Predicted Role")
            st.write(pred_label)
        with c2:
            st.subheader("Confidence Score")
            st.write(f"{confidence:.4f}")

        st.subheader("Extracted Skills")
        if extracted:
            st.write(", ".join(extracted))
        else:
            st.write("No skills matched from the predefined dictionary.")

        st.subheader("Missing Skills")
        if missing:
            st.write(", ".join(missing))
        else:
            st.write("None. The resume appears to cover the required skills in our mapping.")


if __name__ == "__main__":
    main()

