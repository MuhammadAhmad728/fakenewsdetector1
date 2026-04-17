"""
baseline_benchmark.py
=====================
Tests all three models on a set of known real and fake news statements.
Produces a benchmark comparison table and saves results as a chart.
"""

import os
import re
import joblib
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

os.makedirs("static", exist_ok=True)

# ─────────────────────────────────────────────
# Stopwords (same as app.py)
# ─────────────────────────────────────────────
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


def preprocess_text(text):
    """Clean text the same way training data was cleaned."""
    text   = text.lower()
    text   = re.sub(r"[^a-zA-Z\s]", " ", text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in STOP_WORDS]
    return " ".join(tokens)


# ─────────────────────────────────────────────
# Load models
# ─────────────────────────────────────────────
print("Loading models...")
baseline_model   = joblib.load("fake_news_model.pkl")
tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

cnn_model  = load_model("cnn_fake_news_model.keras")
lstm_model = load_model("lstm_fake_news_model.keras")
print("Models loaded.")

MAX_LEN = 300

# ─────────────────────────────────────────────
# Benchmark statements
# True label: 0 = Real, 1 = Fake
# ─────────────────────────────────────────────
test_cases = [
    # Real news
    ("On June 23 the UK voted 52 to 48 percent to leave the European Union in a historic referendum leading to the resignation of Prime Minister David Cameron.", 0),
    ("The Federal Reserve raised interest rates following its committee meeting in Washington as the economy showed signs of growth.", 0),
    ("Senate Republicans passed the Tax Cuts and Jobs Act with a 51 to 49 vote reducing the corporate tax rate from 35 to 21 percent.", 0),
    ("Amazon reported its highest quarterly profits driven by strong cloud computing and online retail revenue growth.", 0),
    ("The World Health Organization declared the end of the COVID-19 global health emergency after three years.", 0),
    # Fake news
    ("Leaked documents confirmed that Hillary Clinton personally ordered the assassination of FBI agents investigating her private email server.", 1),
    ("Multiple witnesses claim Barack Obama was secretly born in Kenya and his birth certificate was forged by Democratic Party officials.", 1),
    ("Government insiders revealed that the September 11 attacks were planned by senior members of the Bush administration.", 1),
    ("Scientists have confirmed that vaccines contain microchips that allow the government to track and control citizens.", 1),
    ("Donald Trump was secretly replaced by a body double after leaving the White House in January 2021.", 1),
]

# ─────────────────────────────────────────────
# Run predictions
# ─────────────────────────────────────────────
results = []

for text, true_label in test_cases:
    cleaned = preprocess_text(text)

    # Baseline
    vec          = tfidf_vectorizer.transform([cleaned])
    probs        = baseline_model.predict_proba(vec)[0]
    baseline_pred = "Fake" if probs[1] > probs[0] else "Real"

    # CNN
    seq        = tokenizer.texts_to_sequences([cleaned])
    padded     = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
    cnn_score  = float(cnn_model.predict(padded, verbose=0)[0][0])
    cnn_pred   = "Fake" if cnn_score > 0.5 else "Real"

    # LSTM
    lstm_score = float(lstm_model.predict(padded, verbose=0)[0][0])
    lstm_pred  = "Fake" if lstm_score < 0.5 else "Real"

    # Weighted voting
    fake_votes = 0
    if baseline_pred == "Fake": fake_votes += 2
    if cnn_pred      == "Fake": fake_votes += 1
    if lstm_pred     == "Fake": fake_votes += 1
    final = "Fake" if fake_votes >= 3 else "Real"

    true_label_str = "Fake" if true_label == 1 else "Real"
    correct        = "✓" if final == true_label_str else "✗"

    results.append({
        "Text":      text[:60] + "...",
        "True":      true_label_str,
        "Baseline":  baseline_pred,
        "CNN":       cnn_pred,
        "LSTM":      lstm_pred,
        "Final":     final,
        "Correct":   correct
    })

    print(f"{correct} True={true_label_str:4} | Baseline={baseline_pred:4} CNN={cnn_pred:4} LSTM={lstm_pred:4} Final={final:4} | {text[:50]}")

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
df_results = pd.DataFrame(results)
correct_count = df_results["Correct"].value_counts().get("✓", 0)
total         = len(df_results)
accuracy      = correct_count / total * 100

print(f"\nBenchmark Accuracy: {correct_count}/{total} = {accuracy:.1f}%")

# ─────────────────────────────────────────────
# Save benchmark chart
# ─────────────────────────────────────────────
model_names = ["Baseline", "CNN", "LSTM", "Final (Weighted)"]
model_correct = []

for col in ["Baseline", "CNN", "LSTM", "Final"]:
    correct = sum(1 for _, row in df_results.iterrows()
                  if row[col] == row["True"])
    model_correct.append(correct / total * 100)

plt.figure(figsize=(9, 5))
bars = plt.bar(model_names, model_correct,
               color=["#4e79a7", "#f28e2b", "#e15759", "#59a14f"])
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 1,
             f"{yval:.1f}%", ha="center", fontsize=11)
plt.title("Benchmark Accuracy Comparison Across Models", fontsize=14)
plt.ylabel("Accuracy (%)")
plt.ylim(0, 110)
plt.tight_layout()
plt.savefig("static/benchmark_comparison.png")
plt.close()
print("Saved: static/benchmark_comparison.png")
print("\nBenchmark complete!")