import pandas as pd
import numpy as np
import joblib
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =========================
# Load data
# =========================
df = pd.read_csv("cleaned_data.csv")

# Use cleaned text and label
X_text = df["clean_text"].astype(str)
y = df["label"]

# Same split for all models
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text, y, test_size=0.2, random_state=42
)

# =========================
# Load baseline model + vectorizer
# =========================
baseline_model = joblib.load("fake_news_model.pkl")
tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")

X_test_tfidf = tfidf_vectorizer.transform(X_test_text)
baseline_pred = baseline_model.predict(X_test_tfidf)

# =========================
# Load tokenizer + deep models
# =========================
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

cnn_model = load_model("cnn_fake_news_model.h5")
lstm_model = load_model("lstm_fake_news_model.h5")

MAX_LEN = 300

X_test_seq = tokenizer.texts_to_sequences(X_test_text)
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN)

cnn_pred_prob = cnn_model.predict(X_test_pad, verbose=0)
cnn_pred = (cnn_pred_prob >= 0.5).astype(int).flatten()

lstm_pred_prob = lstm_model.predict(X_test_pad, verbose=0)
lstm_pred = (lstm_pred_prob >= 0.5).astype(int).flatten()

# =========================
# Metrics function
# =========================
def get_metrics(y_true, y_pred, model_name):
    return {
        "Model": model_name,
        "Accuracy": round(accuracy_score(y_true, y_pred) * 100, 2),
        "Precision": round(precision_score(y_true, y_pred) * 100, 2),
        "Recall": round(recall_score(y_true, y_pred) * 100, 2),
        "F1 Score": round(f1_score(y_true, y_pred) * 100, 2),
    }

results = [
    get_metrics(y_test, baseline_pred, "Baseline"),
    get_metrics(y_test, cnn_pred, "CNN"),
    get_metrics(y_test, lstm_pred, "LSTM"),
]

results_df = pd.DataFrame(results)
results_df.to_csv("model_results.csv", index=False)

print("\nModel Results:")
print(results_df)

# =========================
# Save comparison graph
# =========================
plt.figure(figsize=(9, 5))
plt.bar(results_df["Model"], results_df["Accuracy"])
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

for i, score in enumerate(results_df["Accuracy"]):
    plt.text(i, score + 1, f"{score}%", ha="center")

plt.tight_layout()
plt.savefig("static/model_chart.png")
plt.close()

# =========================
# Save confusion matrices
# =========================
model_preds = {
    "baseline": baseline_pred,
    "cnn": cnn_pred,
    "lstm": lstm_pred
}

for name, pred in model_preds.items():
    cm = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fake", "Real"])
    disp.plot(cmap="Blues")
    plt.title(f"{name.upper()} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"static/{name}_confusion_matrix.png")
    plt.close()

print("\nSaved:")
print("- model_results.csv")
print("- static/model_chart.png")
print("- static/baseline_confusion_matrix.png")
print("- static/cnn_confusion_matrix.png")
print("- static/lstm_confusion_matrix.png")