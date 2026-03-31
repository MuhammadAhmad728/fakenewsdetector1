import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from flask import Flask, render_template, request
import numpy as np
import joblib
import pickle
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# ===== Load models =====
baseline_model = joblib.load("fake_news_model.pkl")
tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

cnn_model = load_model("cnn_fake_news_model.h5")
lstm_model = load_model("lstm_fake_news_model.h5")

MAX_LEN = 300


# ===== Validate input =====
def is_valid_article(text):
    words = text.split()

    if len(words) < 3:
        return False

    letters = sum(c.isalpha() for c in text)
    if letters / max(len(text), 1) < 0.5:
        return False

    return True


# ===== Home route =====
@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = None
    news_text = ""

    if request.method == "POST":
        news_text = request.form["news_text"].strip()

        if not news_text:
            error = "Please enter text."
        elif not is_valid_article(news_text):
            error = "Enter a proper sentence or article (not random words)."
        else:
            # Baseline
            baseline_vector = tfidf_vectorizer.transform([news_text])
            baseline_pred = baseline_model.predict(baseline_vector)[0]

            if hasattr(baseline_model, "predict_proba"):
                baseline_probs = baseline_model.predict_proba(baseline_vector)[0]
                baseline_conf = float(np.max(baseline_probs) * 100)
            else:
                baseline_conf = 0.0

            baseline_label = "True" if baseline_pred == 1 else "False"

            # CNN / LSTM
            seq = tokenizer.texts_to_sequences([news_text])
            padded = pad_sequences(seq, maxlen=MAX_LEN)

            cnn_score = float(cnn_model.predict(padded, verbose=0)[0][0])
            cnn_label = "True" if cnn_score >= 0.5 else "False"
            cnn_conf = cnn_score * 100 if cnn_score >= 0.5 else (1 - cnn_score) * 100

            lstm_score = float(lstm_model.predict(padded, verbose=0)[0][0])
            lstm_label = "True" if lstm_score >= 0.5 else "False"
            lstm_conf = lstm_score * 100 if lstm_score >= 0.5 else (1 - lstm_score) * 100

            # Final (majority vote)
            labels = [baseline_label, cnn_label, lstm_label]
            final_prediction = "True" if labels.count("True") >= 2 else "False"

            confs = []
            if baseline_label == final_prediction:
                confs.append(baseline_conf)
            if cnn_label == final_prediction:
                confs.append(cnn_conf)
            if lstm_label == final_prediction:
                confs.append(lstm_conf)

            final_confidence = sum(confs) / len(confs) if confs else 0.0

            result = {
                "final_prediction": final_prediction,
                "final_confidence": round(final_confidence, 2),
                "baseline_prediction": baseline_label,
                "baseline_confidence": round(baseline_conf, 2),
                "cnn_prediction": cnn_label,
                "cnn_confidence": round(cnn_conf, 2),
                "lstm_prediction": lstm_label,
                "lstm_confidence": round(lstm_conf, 2)
            }

    return render_template("index.html", result=result, error=error, news_text=news_text)


# ===== Dashboard =====
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


if __name__ == "__main__":
    app.run(debug=True)