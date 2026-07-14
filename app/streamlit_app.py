import streamlit as st
import numpy as np
import pandas as pd
import json
import re
import matplotlib.pyplot as plt   

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences


# -----------------------------
# Load Model and Tokenizer
# -----------------------------
model = load_model(r"../models/toxic_comment_model.h5")

with open(r"../models/tokenizer.json") as f:
    data = json.load(f)
    tokenizer = tokenizer_from_json(data)

MAX_LEN = 150

# -----------------------------
# Text Preprocessing Function
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -----------------------------
# Prediction Function
# -----------------------------
def predict_toxicity(texts):
    cleaned = [clean_text(text) for text in texts]
    seqs = tokenizer.texts_to_sequences(cleaned)
    padded = pad_sequences(seqs, maxlen=MAX_LEN)
    preds = model.predict(padded)
    return preds

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🧠 Toxic Comment Detector")
st.markdown("Enter a comment below to detect toxicity:")

# Single comment input
user_input = st.text_area("Enter a comment:")

if st.button("Predict"):
    if user_input.strip() != "":
        preds = predict_toxicity([user_input])[0]
        labels = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
        probs = preds.tolist()

        # Show numeric predictions
        result = {label: round(prob, 2) for label, prob in zip(labels, probs)}
        st.write("### Prediction:")
        st.json(result)

        # Show bar chart
        st.write("### Toxicity Probability Chart")
        fig, ax = plt.subplots()
        ax.bar(labels, probs, color='salmon')
        ax.set_ylim([0, 1])
        ax.set_ylabel("Probability")
        ax.set_xlabel("Label")
        ax.set_title("Toxicity Prediction Probabilities")
        st.pyplot(fig)

    else:
        st.warning("Please enter a comment!")

# Bulk CSV Prediction
st.markdown("---")
st.markdown("### Upload CSV File for Bulk Prediction")
uploaded_file = st.file_uploader("Upload a CSV file with a column named `comment_text`", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    if 'comment_text' in df.columns:
        preds = predict_toxicity(df['comment_text'].tolist())
        labels = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
        pred_df = pd.DataFrame(preds, columns=labels)
        result_df = pd.concat([df, pred_df], axis=1)
        st.dataframe(result_df.head())
        csv = result_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Results", csv, "toxic_predictions.csv", "text/csv")
    else:
        st.error("CSV must contain a `comment_text` column.")
