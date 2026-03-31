import matplotlib.pyplot as plt

# Accuracy results from your models
models = [
    "TF-IDF + Logistic Regression",
    "CNN",
    "LSTM"
]

accuracies = [
    0.98,   # NLP model accuracy (adjust if yours is slightly different)
    0.99,   # CNN accuracy
    0.977   # LSTM accuracy
]

# Create bar chart
plt.figure(figsize=(8,5))

bars = plt.bar(models, accuracies)

# Add accuracy labels on top
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             height,
             f"{height*100:.1f}%",
             ha='center',
             va='bottom')

plt.title("Fake News Detection Model Comparison")
plt.ylabel("Accuracy")
plt.ylim(0.9, 1.0)

plt.xticks(rotation=15)

plt.tight_layout()

# Save graph
plt.savefig("model_comparison.png")

plt.show()