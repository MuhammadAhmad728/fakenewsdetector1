import os
import matplotlib.pyplot as plt
import pandas as pd

# Make sure static folder exists
os.makedirs("static", exist_ok=True)

# =========================
# GRAPH 1: MODEL ACCURACY BAR CHART
# Replace these with your real model accuracies
# =========================
models = ["Logistic Regression", "Naive Bayes", "CNN", "LSTM"]
scores = [85, 83, 92, 90]

plt.figure(figsize=(10, 6))
bars = plt.bar(models, scores)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, yval + 1, f"{yval}%", ha="center")

plt.title("Model Performance Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("static/model_chart.png")
plt.close()

# =========================
# GRAPH 2: PIE CHART FOR DATA DISTRIBUTION
# Uses cleaned_data.csv if available
# If not, uses sample values
# =========================
if os.path.exists("cleaned_data.csv"):
    df = pd.read_csv("cleaned_data.csv")

    if "label" in df.columns:
        fake_count = (df["label"] == 0).sum()
        real_count = (df["label"] == 1).sum()
    else:
        fake_count = 500
        real_count = 500
else:
    fake_count = 500
    real_count = 500

labels = ["Fake News", "Real News"]
sizes = [fake_count, real_count]

plt.figure(figsize=(7, 7))
plt.pie(
    sizes,
    labels=labels,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Fake vs Real News Distribution")
plt.tight_layout()
plt.savefig("static/pie_chart.png")
plt.close()

print("Graphs saved successfully:")
print("- static/model_chart.png")
print("- static/pie_chart.png")