
import ast
import pandas as pd
from pathlib import Path

# Define project paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

INPUT_PATH = SCRIPT_DIR / "ted_main" / "ted_main.csv"
OUTPUT_PATH = PROJECT_DIR / "ted_talks_preprocessed.csv"

# Load the original dataset
df = pd.read_csv(INPUT_PATH)

# Handle missing values in text columns
for column in ["title", "description", "tags"]:
    df[column] = df[column].fillna("")

# Convert the tags into readable text
def clean_tags(value):
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else value
        if isinstance(parsed, list):
            return " ".join(str(tag) for tag in parsed)
    except (ValueError, SyntaxError):
        pass

    return str(value)

df["tags"] = df["tags"].apply(clean_tags)

# Create combined text for recommendations
df["combined_text"] = (
    df["title"].astype(str) + " " +
    df["description"].astype(str) + " " +
    df["tags"].astype(str)
).str.strip()

# Remove rows without a usable title or text
df = df[
    df["title"].str.strip().ne("") &
    df["combined_text"].str.strip().ne("")
].copy()

# Save the preprocessed dataset
df.to_csv(OUTPUT_PATH, index=False)

print("Preprocessing completed successfully!")
print("Number of TED Talks:", len(df))
print("Number of columns:", len(df.columns))
print("Output saved to:", OUTPUT_PATH)
print("\nSample combined text:")
print(df[["title", "combined_text"]].head(3).to_string(index=False))
