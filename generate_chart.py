import matplotlib.pyplot as plt

models = ["Baseline", "CNN", "LSTM"]
scores = [85, 92, 90]   # replace with your real accuracies

plt.figure(figsize=(8, 5))
plt.bar(models, scores)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.savefig("static/model_chart.png")
plt.close()

print("Graph saved as static/model_chart.png")