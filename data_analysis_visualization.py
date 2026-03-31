import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned data
df = pd.read_csv("temp_cleaned_data.csv")

# Create label names
df["label_name"] = df["label"].map({1: "Fake", 0: "True"})

print("\nDataset shape:", df.shape)

print("\nFake vs True counts:")
print(df["label_name"].value_counts())

# Calculate word counts
df["word_count"] = df["clean_text"].apply(lambda x: len(str(x).split()))

print("\nAverage word count by class:")
print(df.groupby("label_name")["word_count"].mean())

print("\nTop subjects:")
print(df["subject"].value_counts().head(10))


# Chart 1 Fake vs True
df["label_name"].value_counts().plot(kind="bar")
plt.title("Fake vs True News Count")
plt.xlabel("News Type")
plt.ylabel("Count")
plt.show()


# Chart 2 Top Subjects
df["subject"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 News Subjects")
plt.xlabel("Subject")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.show()


# Chart 3 Average Word Count
df.groupby("label_name")["word_count"].mean().plot(kind="bar")
plt.title("Average Word Count by News Type")
plt.xlabel("News Type")
plt.ylabel("Average Word Count")
plt.show()


# Chart 4 Word Count Distribution
plt.hist(df["word_count"], bins=50)
plt.title("Distribution of Article Lengths")
plt.xlabel("Word Count")
plt.ylabel("Frequency")
plt.show()