import os
import re
import time

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
matplotlib.use("Agg")

from flask import Flask, render_template, request
import numpy as np
import joblib
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt

app = Flask(__name__)

STOP_WORDS = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here",
    "there","when","where","why","how","all","both","each","few","more","most",
    "other","some","such","no","nor","not","only","own","same","so","than",
    "too","very","s","t","can","will","just","don","should","now","d","ll",
    "m","o","re","ve","y","ain","aren","couldn","didn","doesn","hadn","hasn",
    "haven","isn","ma","mightn","mustn","needn","shan","shouldn","wasn",
    "weren","won","wouldn"
}

baseline_model   = joblib.load("fake_news_model.pkl")
tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

cnn_model  = load_model("cnn_fake_news_model.keras")
lstm_model = load_model("lstm_fake_news_model.keras")

MAX_LEN       = 300
LATEST_RESULT = None


def preprocess_text(text):
    """Clean text the same way training data was preprocessed."""
    text   = text.lower()
    text   = re.sub(r"[^a-zA-Z\s]", " ", text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in STOP_WORDS]
    return " ".join(tokens)


def clamp_conf(value, lo=1.0, hi=99.0):
    """Clamp confidence to honest visible range."""
    return round(float(np.clip(value * 100, lo, hi)), 2)


def is_valid_article(text):
    """Check input is a valid sentence or article."""
    words = text.split()
    if len(words) < 3:
        return False
    letters = sum(c.isalpha() for c in text)
    if letters / max(len(text), 1) < 0.5:
        return False
    return True


def generate_dynamic_graphs(result):
    """Generate bar and pie charts for latest prediction."""
    os.makedirs("static", exist_ok=True)

    model_names = ["Baseline", "CNN", "LSTM"]
    confidences = [
        result["baseline_confidence"],
        result["cnn_confidence"],
        result["lstm_confidence"]
    ]

    colors = []
    for key in ["baseline_prediction", "cnn_prediction", "lstm_prediction"]:
        colors.append("#59a14f" if result[key] == "Real" else "#e15759")

    # Bar chart
    plt.figure(figsize=(7, 5))
    bars = plt.bar(model_names, confidences, color=colors)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1,
                 f"{yval:.1f}%", ha="center", fontsize=11)
    plt.title("Model Confidence for Latest Input")
    plt.ylabel("Confidence (%)")
    plt.ylim(0, 110)
    plt.tight_layout()
    plt.savefig("static/live_bar_chart.png")
    plt.close()

    # Pie chart
    labels     = [result["baseline_prediction"], result["cnn_prediction"], result["lstm_prediction"]]
    real_count = labels.count("Real")
    fake_count = labels.count("Fake")

    plt.figure(figsize=(6, 6))
    plt.pie(
        [real_count, fake_count],
        labels=["Real Votes", "Fake Votes"],
        autopct="%1.1f%%",
        startangle=90,
        colors=["#59a14f", "#e15759"]
    )
    plt.title("Vote Distribution for Latest Input")
    plt.tight_layout()
    plt.savefig("static/live_pie_chart.png")
    plt.close()


@app.route("/", methods=["GET", "POST"])
def home():
    global LATEST_RESULT

    result    = None
    error     = None
    news_text = ""

    if request.method == "POST":
        news_text = request.form.get("news_text", "").strip()

        if not news_text:
            error = "Please enter text."
        elif not is_valid_article(news_text):
            error = "Enter a proper sentence or article."
        else:
            try:
                # Step 1: Preprocess text
                cleaned_text = preprocess_text(news_text)
                print(f"[DEBUG] Cleaned: {cleaned_text[:80]}")

                # Step 2: Baseline prediction
                baseline_vector = tfidf_vectorizer.transform([cleaned_text])
                baseline_probs  = baseline_model.predict_proba(baseline_vector)[0]
                real_prob = float(baseline_probs[0])
                fake_prob = float(baseline_probs[1])
                print(f"[DEBUG] Baseline real={real_prob:.3f} fake={fake_prob:.3f}")

                if fake_prob > real_prob:
                    baseline_label = "Fake"
                    baseline_conf  = clamp_conf(fake_prob)
                else:
                    baseline_label = "Real"
                    baseline_conf  = clamp_conf(real_prob)

                # Step 3: Tokenise for CNN and LSTM
                seq    = tokenizer.texts_to_sequences([cleaned_text])
                padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")

                # Step 4: CNN prediction (score > 0.5 = Fake)
                cnn_score = float(cnn_model.predict(padded, verbose=0)[0][0])
                print(f"[DEBUG] CNN score={cnn_score:.4f}")
                if cnn_score > 0.5:
                    cnn_label = "Fake"
                    cnn_conf  = clamp_conf(cnn_score)
                else:
                    cnn_label = "Real"
                    cnn_conf  = clamp_conf(1.0 - cnn_score)

                # Step 5: LSTM prediction (score < 0.5 = Fake, opposite of CNN)
                lstm_score = float(lstm_model.predict(padded, verbose=0)[0][0])
                print(f"[DEBUG] LSTM score={lstm_score:.4f}")
                if lstm_score < 0.5:
                    lstm_label = "Fake"
                    lstm_conf  = clamp_conf(1.0 - lstm_score)
                else:
                    lstm_label = "Real"
                    lstm_conf  = clamp_conf(lstm_score)

                # Step 6: Simple majority voting — 2 out of 3 wins ✅ FIXED
                model_labels = [baseline_label, cnn_label, lstm_label]
                print(f"[DEBUG] Votes: {model_labels}")
                final_prediction = "Fake" if model_labels.count("Fake") >= 2 else "Real"

                # Step 7: Average confidence of agreeing models
                agreeing_confs = []
                if baseline_label == final_prediction: agreeing_confs.append(baseline_conf)
                if cnn_label      == final_prediction: agreeing_confs.append(cnn_conf)
                if lstm_label     == final_prediction: agreeing_confs.append(lstm_conf)

                final_confidence = round(
                    sum(agreeing_confs) / len(agreeing_confs) if agreeing_confs else 0.0, 2
                )

                result = {
                    "final_prediction":    final_prediction,
                    "final_confidence":    final_confidence,
                    "baseline_prediction": baseline_label,
                    "baseline_confidence": baseline_conf,
                    "cnn_prediction":      cnn_label,
                    "cnn_confidence":      cnn_conf,
                    "lstm_prediction":     lstm_label,
                    "lstm_confidence":     lstm_conf,
                    "news_text":           news_text,
                }

                LATEST_RESULT = result
                generate_dynamic_graphs(result)

            except Exception as e:
                import traceback
                traceback.print_exc()
                error = "Something went wrong while processing the text. Please try again."

    return render_template("index.html", result=result, error=error, news_text=news_text)


@app.route("/dashboard")
def dashboard():
    graph_version = int(time.time())
    return render_template("dashboard.html", result=LATEST_RESULT, graph_version=graph_version)


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, threaded=False)