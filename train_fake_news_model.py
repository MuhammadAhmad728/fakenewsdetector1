import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# -----------------------------
# Step 1: Load cleaned dataset
# -----------------------------
df = pd.read_csv("temp_cleaned_data.csv")

print("Dataset loaded successfully.")
print("Shape:", df.shape)
print(df.head())

# Keep only the columns we need
df = df[["clean_text", "label"]].dropna()

print("\nAfter selecting columns and dropping missing values:")
print(df.shape)

# -----------------------------
# Step 2: Define input and target
# -----------------------------
X = df["clean_text"]
y = df["label"]

# Split into training and testing sets
# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# -----------------------------
# Step 3: Convert text to numbers using TF-IDF
# -----------------------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7,
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF training shape:", X_train_tfidf.shape)
print("TF-IDF testing shape:", X_test_tfidf.shape)

# -----------------------------
# Step 4: Create the model
# -----------------------------
model = LogisticRegression(max_iter=1000)

# -----------------------------
# Step 5: Train the model
# -----------------------------
print("\nTraining model...")
model.fit(X_train_tfidf, y_train)
print("Training complete.")

# -----------------------------
# Step 6: Make predictions
# -----------------------------
y_pred = model.predict(X_test_tfidf)

# -----------------------------
# Step 7: Evaluate performance
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["True", "Fake"]))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Display confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["True", "Fake"])
disp.plot()
plt.title("Confusion Matrix - Fake News Detection")
plt.show()

# -----------------------------
# Step 8: Save the model and vectorizer
# -----------------------------
joblib.dump(model, "fake_news_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel saved as fake_news_model.pkl")
print("Vectorizer saved as tfidf_vectorizer.pkl")