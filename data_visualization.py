"""
data_visualization.py
=====================
Generates visualisation charts for the Fake News Detection dataset.
Run this script to produce charts saved in the static/ folder.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from collections import Counter
import re
import os

os.makedirs("static", exist_ok=True)

# ─────────────────────────────────────────────
# Load dataset
# ─────────────────────────────────────────────
df = pd.read_csv("temp_cleaned_data.csv")
df = df[["clean_text", "label"]].dropna()

print("Dataset loaded. Shape:", df.shape)
print("Label distribution:")
print(df["label"].value_counts())

# ─────────────────────────────────────────────
# Chart 1: Fake vs Real distribution (Pie chart)
# ─────────────────────────────────────────────
label_counts = df["label"].value_counts()
labels       = ["Real News", "Fake News"]
sizes        = [label_counts[0], label_counts[1]]
colors       = ["#59a14f", "#e15759"]

plt.figure(figsize=(7, 7))
plt.pie(sizes, labels=labels, autopct="%1.1f%%", colors=colors, startangle=90)
plt.title("Distribution of Real vs Fake News Articles", fontsize=14)
plt.tight_layout()
plt.savefig("static/label_distribution.png")
plt.close()
print("Saved: static/label_distribution.png")

# ─────────────────────────────────────────────
# Chart 2: Text length distribution
# ─────────────────────────────────────────────
df["text_length"] = df["clean_text"].apply(lambda x: len(x.split()))

real_lengths = df[df["label"] == 0]["text_length"]
fake_lengths = df[df["label"] == 1]["text_length"]

plt.figure(figsize=(10, 5))
plt.hist(real_lengths, bins=50, alpha=0.6, color="#59a14f", label="Real News")
plt.hist(fake_lengths, bins=50, alpha=0.6, color="#e15759", label="Fake News")
plt.title("Text Length Distribution (Word Count)", fontsize=14)
plt.xlabel("Number of Words")
plt.ylabel("Number of Articles")
plt.legend()
plt.tight_layout()
plt.savefig("static/text_length_distribution.png")
plt.close()
print("Saved: static/text_length_distribution.png")

# ─────────────────────────────────────────────
# Chart 3: Average text length comparison
# ─────────────────────────────────────────────
avg_lengths = [real_lengths.mean(), fake_lengths.mean()]
categories  = ["Real News", "Fake News"]
bar_colors  = ["#59a14f", "#e15759"]

plt.figure(figsize=(7, 5))
bars = plt.bar(categories, avg_lengths, color=bar_colors)
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 1,
             f"{yval:.0f} words", ha="center", fontsize=12)
plt.title("Average Article Length: Real vs Fake News", fontsize=14)
plt.ylabel("Average Word Count")
plt.tight_layout()
plt.savefig("static/avg_text_length.png")
plt.close()
print("Saved: static/avg_text_length.png")

# ─────────────────────────────────────────────
# Chart 4: Top 15 most common words in Fake news
# ─────────────────────────────────────────────
fake_text  = " ".join(df[df["label"] == 1]["clean_text"].tolist())
fake_words = re.findall(r"\b[a-z]{4,}\b", fake_text.lower())
fake_freq  = Counter(fake_words).most_common(15)

words  = [w[0] for w in fake_freq]
counts = [w[1] for w in fake_freq]

plt.figure(figsize=(10, 5))
plt.barh(words[::-1], counts[::-1], color="#e15759")
plt.title("Top 15 Most Common Words in Fake News", fontsize=14)
plt.xlabel("Frequency")
plt.tight_layout()
plt.savefig("static/fake_word_frequency.png")
plt.close()
print("Saved: static/fake_word_frequency.png")

# ─────────────────────────────────────────────
# Chart 5: Top 15 most common words in Real news
# ─────────────────────────────────────────────
real_text  = " ".join(df[df["label"] == 0]["clean_text"].tolist())
real_words = re.findall(r"\b[a-z]{4,}\b", real_text.lower())
real_freq  = Counter(real_words).most_common(15)

words  = [w[0] for w in real_freq]
counts = [w[1] for w in real_freq]

plt.figure(figsize=(10, 5))
plt.barh(words[::-1], counts[::-1], color="#59a14f")
plt.title("Top 15 Most Common Words in Real News", fontsize=14)
plt.xlabel("Frequency")
plt.tight_layout()
plt.savefig("static/real_word_frequency.png")
plt.close()
print("Saved: static/real_word_frequency.png")

# ─────────────────────────────────────────────
# Chart 6: Dataset size summary bar chart
# ─────────────────────────────────────────────
plt.figure(figsize=(7, 5))
bars = plt.bar(["Real News", "Fake News"],
               [label_counts[0], label_counts[1]],
               color=["#59a14f", "#e15759"])
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 50,
             f"{yval:,}", ha="center", fontsize=12)
plt.title("Total Articles: Real vs Fake News", fontsize=14)
plt.ylabel("Number of Articles")
plt.tight_layout()
plt.savefig("static/dataset_summary.png")
plt.close()
print("Saved: static/dataset_summary.png")

print("\nAll charts generated successfully in static/ folder!")