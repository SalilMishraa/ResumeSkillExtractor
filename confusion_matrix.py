import torch
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import joblib

from preprocess import clean_text

# load dataset
df = pd.read_csv("dataset/Resume.csv")
df = df[["Resume_str", "Category"]]
df.columns = ["text", "label"]
df["text"] = df["text"].apply(clean_text)

# load model
model_path = "models/distilbert_skill_extractor"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

label_encoder = joblib.load("models/label_encoder.joblib")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

y_true = []
y_pred = []

for _, row in df.iterrows():
    text = row["text"]
    label = row["label"]

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()

    y_true.append(label)
    y_pred.append(label_encoder.inverse_transform([pred])[0])

cm = confusion_matrix(y_true, y_pred, labels=label_encoder.classes_)

plt.figure(figsize=(12,10))
sns.heatmap(cm, cmap="Blues", xticklabels=False, yticklabels=False)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("results/confusion_matrix.png")
plt.show()