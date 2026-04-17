import pickle
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

# Step 1: Load dataset
df = pd.read_csv("temp_cleaned_data.csv")
df = df[["clean_text", "label"]].dropna()

print("Dataset loaded. Shape:", df.shape)
print("Label distribution:")
print(df["label"].value_counts())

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

X_train_pad = pad_sequences(X_train_seq, maxlen=max_length, padding="post", truncating="post")
X_test_pad  = pad_sequences(X_test_seq,  maxlen=max_length, padding="post", truncating="post")

# Step 4: Build CNN model
model = Sequential([
    Embedding(input_dim=max_words, output_dim=32, input_length=max_length),
    Conv1D(filters=32, kernel_size=5, activation="relu", kernel_regularizer=l2(0.001)),
    GlobalMaxPooling1D(),
    Dense(16, activation="relu", kernel_regularizer=l2(0.001)),
    Dropout(0.6),
    Dense(1, activation="sigmoid")
])

# Step 5: Compile
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
print("\nCNN Model Summary:")
model.summary()

# Step 6: Callbacks
early_stopping = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1)
reduce_lr      = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1)

# Step 7: Train
history = model.fit(
    X_train_pad, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# Step 8: Evaluate
loss, accuracy = model.evaluate(X_test_pad, y_test, verbose=1)
print("\nTest Accuracy:", accuracy)

y_pred_prob = model.predict(X_test_pad, verbose=0)
y_pred      = (y_pred_prob > 0.5).astype(int)

print("\nPrediction probability range:")
print("Min:",  float(y_pred_prob.min()))
print("Max:",  float(y_pred_prob.max()))
print("Mean:", float(y_pred_prob.mean()))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 9: Save model and tokenizer
model.save("cnn_fake_news_model.keras")
print("\nCNN model saved as cnn_fake_news_model.keras")

with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)
print("Tokenizer saved as tokenizer.pkl")

# Step 10: Plot
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"],     label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("CNN Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("static/cnn_accuracy.png")
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"],     label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("CNN Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("static/cnn_loss.png")
plt.show()