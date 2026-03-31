import pandas as pd

# Load cleaned dataset
df = pd.read_csv("temp_cleaned_data.csv")

# Keep only useful columns
df = df[["clean_text", "label"]]

print(df.head())

# Save final dataset
df.to_csv("final_dataset.csv", index=False)

print("Final dataset saved as final_dataset.csv")