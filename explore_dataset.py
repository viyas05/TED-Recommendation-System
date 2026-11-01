
from pathlib import Path
import ast
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"

TED_MAIN_PATH = DATASET_DIR / "ted_main" / "ted_main.csv"
TRANSCRIPTS_PATH = DATASET_DIR / "transcripts.csv"

MERGED_PATH = DATASET_DIR / "ted_talks_merged.csv"
PREPROCESSED_PATH = PROJECT_DIR / "ted_talks_preprocessed.csv"

print("=" * 60)
print("TED TALKS DATASET EXPLORATION AND PREPROCESSING")
print("=" * 60)

# --------------------------------------------------
# 2. CHECK INPUT FILES
# --------------------------------------------------

for file_path in [TED_MAIN_PATH, TRANSCRIPTS_PATH]:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required dataset file not found: {file_path}"
        )

# --------------------------------------------------
# 3. LOAD DATASETS
# --------------------------------------------------

print("\nLoading TED metadata...")
ted_df = pd.read_csv(TED_MAIN_PATH, encoding="utf-8")

print("Loading TED transcripts...")

# The transcript CSV contains characters that may not
# be valid UTF-8, so use latin-1 for this file.
transcripts_df = pd.read_csv(
    TRANSCRIPTS_PATH,
    encoding="latin-1",
    low_memory=False
)

print("\nTED metadata shape:", ted_df.shape)
print("Transcript dataset shape:", transcripts_df.shape)

print("\nMetadata columns:")
print(ted_df.columns.tolist())

print("\nTranscript columns:")
print(transcripts_df.columns.tolist())

# --------------------------------------------------
# 4. VALIDATE REQUIRED COLUMNS
# --------------------------------------------------

for column in ["url", "title", "description", "tags"]:
    if column not in ted_df.columns:
        raise ValueError(
            f"Required column '{column}' is missing from TED metadata."
        )

if "url" not in transcripts_df.columns:
    raise ValueError(
        "The transcript dataset does not contain a 'url' column."
    )

transcript_column = next(
    (
        column
        for column in ["transcript", "transcripts"]
        if column in transcripts_df.columns
    ),
    None
)

if transcript_column is None:
    raise ValueError(
        "No 'transcript' or 'transcripts' column was found."
    )

if transcript_column != "transcript":
    transcripts_df = transcripts_df.rename(
        columns={transcript_column: "transcript"}
    )

# --------------------------------------------------
# 5. CLEAN URL VALUES
# --------------------------------------------------

ted_df["url"] = ted_df["url"].astype("string").str.strip()
transcripts_df["url"] = (
    transcripts_df["url"].astype("string").str.strip()
)

ted_df = ted_df.dropna(subset=["url"]).copy()
transcripts_df = transcripts_df.dropna(subset=["url"]).copy()

# Remove duplicate URLs from the transcript dataset.
transcripts_df = transcripts_df.drop_duplicates(
    subset=["url"],
    keep="first"
)

# --------------------------------------------------
# 6. MERGE METADATA AND TRANSCRIPTS
# --------------------------------------------------

print("\nMerging metadata and transcripts...")

df = pd.merge(
    ted_df,
    transcripts_df[["url", "transcript"]],
    on="url",
    how="left",
    validate="one_to_one"
)

print("Merged dataset shape:", df.shape)

df.to_csv(MERGED_PATH, index=False, encoding="utf-8")
print("Merged dataset saved:", MERGED_PATH)

# --------------------------------------------------
# 7. BASIC DATASET EXPLORATION
# --------------------------------------------------

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values before preprocessing:")
print(
    df.isnull()
    .sum()
    .sort_values(ascending=False)
    .head(15)
)

print("\nFully duplicated rows:", df.duplicated().sum())
print("Duplicate talk URLs:", df["url"].duplicated().sum())

print("\nUnique talk titles:", df["title"].nunique())

# --------------------------------------------------
# 8. CLEAN TEXT COLUMNS
# --------------------------------------------------

text_columns = ["title", "description", "tags", "transcript"]

for column in text_columns:
    df[column] = df[column].fillna("").astype(str)

# --------------------------------------------------
# 9. REMOVE DUPLICATE TALKS
# --------------------------------------------------

df = df.drop_duplicates(subset=["url"], keep="first").copy()

# --------------------------------------------------
# 10. PROCESS TAGS
# --------------------------------------------------

def process_tags(value):
    """Convert list-like TED tags into readable text."""

    if not isinstance(value, str):
        return ""

    try:
        tags = ast.literal_eval(value)

        if isinstance(tags, list):
            return " ".join(str(tag) for tag in tags)

    except (ValueError, SyntaxError):
        pass

    return value


df["tags_text"] = df["tags"].apply(process_tags)

# --------------------------------------------------
# 11. FEATURE ENGINEERING
# --------------------------------------------------

# Combine title, description, tags, and transcript
# into one text feature for the recommendation model.

df["combined_text"] = (
    df["title"] + " "
    + df["description"] + " "
    + df["tags_text"] + " "
    + df["transcript"]
).str.lower().str.strip()

# Remove rows without any usable recommendation text.
df = df[df["combined_text"].ne("")].copy()

# --------------------------------------------------
# 12. FINAL DATA VALIDATION
# --------------------------------------------------

print("\nMissing values after text cleaning:")
print(df[text_columns].isnull().sum())

print("\nFinal preprocessed dataset shape:", df.shape)

print("\nSample combined text:")
if not df.empty:
    print(df.iloc[0]["combined_text"][:500])

# --------------------------------------------------
# 13. SAVE PREPROCESSED DATASET
# --------------------------------------------------

df.to_csv(
    PREPROCESSED_PATH,
    index=False,
    encoding="utf-8"
)

print("\nPreprocessed dataset saved successfully:")
print(PREPROCESSED_PATH)

# --------------------------------------------------
# 14. EDA CHART 1: TALK DURATION
# --------------------------------------------------

if "duration" in df.columns:
    duration_minutes = (
        pd.to_numeric(df["duration"], errors="coerce") / 60
    )

    duration_minutes = duration_minutes.dropna()
    duration_minutes = duration_minutes[
        (duration_minutes >= 0) & (duration_minutes <= 60)
    ]

    if not duration_minutes.empty:
        plt.figure(figsize=(8, 5))
        plt.hist(duration_minutes, bins=30)
        plt.title("TED Talk Duration Distribution")
        plt.xlabel("Duration (minutes)")
        plt.ylabel("Number of Talks")
        plt.tight_layout()

        chart_path = PROJECT_DIR / "talk_length_distribution.png"
        plt.savefig(chart_path)
        plt.close()

        print("\nDuration chart saved:", chart_path)

# --------------------------------------------------
# 15. EDA CHART 2: MOST FREQUENT TAGS
# --------------------------------------------------

tag_series = (
    df["tags_text"]
    .str.split()
    .explode()
    .str.strip()
)

tag_series = tag_series[tag_series.ne("")]

if not tag_series.empty:
    top_tags = tag_series.value_counts().head(15)

    plt.figure(figsize=(10, 6))
    top_tags.sort_values().plot(kind="barh")
    plt.title("Top 15 TED Talk Tags")
    plt.xlabel("Frequency")
    plt.ylabel("Tag")
    plt.tight_layout()

    chart_path = PROJECT_DIR / "tag_frequency.png"
    plt.savefig(chart_path)
    plt.close()

    print("Tag frequency chart saved:", chart_path)

# --------------------------------------------------
# 16. COMPLETION SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("DATA EXPLORATION AND PREPROCESSING COMPLETED")
print("=" * 60)

print("Total talks:", len(df))
print("Preprocessed dataset:", PREPROCESSED_PATH)
print("\nNext step: Run dataset/recommendation.py")
