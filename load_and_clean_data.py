import pandas as pd
import re

# Load datasets
fake_df = pd.read_csv("Fake.csv")
true_df = pd.read_csv("True.csv")

print("Fake dataset shape:", fake_df.shape)
print("True dataset shape:", true_df.shape)

# Add labels
fake_df["label"] = 1
true_df["label"] = 0

# Combine datasets
df = pd.concat([fake_df, true_df], ignore_index=True)

# Shuffle rows
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("Combined dataset shape:", df.shape)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Remove rows with missing title or text
df = df.dropna(subset=["title", "text"])

# Remove duplicates
df = df.drop_duplicates()

print("\nDataset after cleaning:", df.shape)


# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Apply cleaning
df["clean_text"] = df["text"].apply(clean_text)

# Save temporary dataset
df.to_csv("temp_cleaned_data.csv", index=False)

print("\nCleaned data saved as temp_cleaned_data.csv")