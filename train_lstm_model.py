import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Step 1: Load dataset
df = pd.read_csv("temp_cleaned_data.csv")
df = df[["clean_text", "label"]].dropna()

print("Dataset loaded. Shape:", df.shape)

X = df["clean_text"].astype(str)
y = df["label"]

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Step 3: Tokenization
max_words  = 10000
max_length = 300

tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq  = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=max_length, padding="post")
X_test_pad  = pad_sequences(X_test_seq,  maxlen=max_length, padding="post")

# Step 4: Build LSTM model
model = Sequential([
    Embedding(max_words, 64, input_length=max_length),
    LSTM(64),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

# Step 5: Compile
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
print(model.summary())

# Step 6: Train
history = model.fit(
    X_train_pad, y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.2
)

# Step 7: Evaluate
loss, accuracy = model.evaluate(X_test_pad, y_test)
print("\nTest Accuracy:", accuracy)

y_pred_prob = model.predict(X_test_pad)
y_pred      = (y_pred_prob > 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 8: Save model
model.save("lstm_fake_news_model.keras")
print("\nLSTM model saved as lstm_fake_news_model.keras")

# Step 9: Plot
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"],     label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("LSTM Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("static/lstm_accuracy.png")
plt.show()