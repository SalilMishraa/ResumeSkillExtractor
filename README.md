# AI Resume Skill Extractor

This project fine-tunes `distilbert-base-uncased` (multi-class) to predict a resume category, then uses a predefined skill keyword dictionary to extract skills and show what skills appear to be missing.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

The script saves the model + tokenizer to `models/distilbert_skill_extractor` and the label encoder to `models/label_encoder.joblib`.

## Run UI

```bash
streamlit run app.py
```

## Dataset

Expected file: `dataset/Resume.csv`

