# 🚨 Toxic Comment Detection with Deep Learning

A Streamlit-powered web app that uses an LSTM-based deep learning model to detect toxic comments in real-time across multiple toxicity categories.

## 📌 Problem Statement
Online platforms face the issue of toxic, offensive, and harmful comments. This project builds a text classification model to flag such comments as toxic, severe_toxic, obscene, insult, threat, or identity_hate.

## 🔧 Technologies Used
- Python
- TensorFlow + Keras
- NLP (Tokenizer, Padding)
- LSTM (Bi-directional)
- Streamlit (Web UI)
- Pandas, Numpy, Seaborn, Matplotlib

## 📁 Project Structure
- `notebooks/`: Data loading, EDA, model training
- `models/`: Saved LSTM model and tokenizer
- `app/`: Streamlit frontend for predictions
- `data/`: Training and test datasets

## 🚀 Run the App

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py

