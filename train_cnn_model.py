import pickle
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Step 1: Load dataset
# -----------------------------
df = pd.read_csv("temp_cleaned_data.csv")

df = df[["clean_text", "label"]].dropna()

print("Dataset loaded.")
print("Shape:", df.shape)

X = df["clean_text"].astype(str)
y = df["label"]

# -----------------------------
# Step 2: Split dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# -----------------------------
# Step 3: Tokenization
# -----------------------------
max_words = 10000
max_length = 300

tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=max_length, padding="post", truncating="post")
X_test_pad = pad_sequences(X_test_seq, maxlen=max_length, padding="post", truncating="post")

print("Padded training shape:", X_train_pad.shape)
print("Padded testing shape:", X_test_pad.shape)

# -----------------------------
# Step 4: Build CNN model
# -----------------------------
model = Sequential([
    Embedding(input_dim=max_words, output_dim=64, input_length=max_length),
    Conv1D(filters=128, kernel_size=5, activation="relu"),
    GlobalMaxPooling1D(),
    Dense(64, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

# -----------------------------
# Step 5: Compile model
# -----------------------------
model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

print("\nCNN Model Summary:")
model.summary()

# -----------------------------
# Step 6: Train model
# -----------------------------
history = model.fit(
    X_train_pad,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.2
)

# -----------------------------
# Step 7: Evaluate model
# -----------------------------
loss, accuracy = model.evaluate(X_test_pad, y_test)
print("\nTest Accuracy:", accuracy)

y_pred_prob = model.predict(X_test_pad)
y_pred = (y_pred_prob > 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["True", "Fake"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# Step 8: Save model
# -----------------------------
model.save("cnn_fake_news_model.h5")
print("\nCNN model saved as cnn_fake_news_model.h5")

# -----------------------------
# Step 9: Save tokenizer   <-- FIXED
# -----------------------------
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)
print("Tokenizer saved as tokenizer.pkl")

# -----------------------------
# Step 10: Plot training history
# -----------------------------
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("CNN Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("CNN Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()