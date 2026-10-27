
import pandas as pd
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Project paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATASET_PATH = PROJECT_DIR / "ted_talks_preprocessed.csv"
MODEL_PATH = PROJECT_DIR / "tfidf_vectorizer.pkl"

# 1. Load the preprocessed dataset
df = pd.read_csv(DATASET_PATH)

# 2. Validate required columns
required_columns = ["title", "combined_text"]
missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# 3. Handle missing values
df["title"] = df["title"].fillna("").astype(str)
df["combined_text"] = (
    df["combined_text"].fillna("").astype(str)
)

# 4. Convert text into numerical TF-IDF vectors
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

tfidf_matrix = tfidf.fit_transform(df["combined_text"])

# 5. Save the fitted TF-IDF vectorizer
joblib.dump(tfidf, MODEL_PATH)

# 6. Calculate similarity between TED Talks
similarity_matrix = cosine_similarity(tfidf_matrix)

print("TF-IDF model created successfully!")
print("Number of TED Talks:", len(df))
print("Number of TF-IDF features:", len(tfidf.get_feature_names_out()))
print("TF-IDF matrix shape:", tfidf_matrix.shape)
print("Similarity matrix shape:", similarity_matrix.shape)
print("TF-IDF vectorizer saved to:", MODEL_PATH)


# 7. Recommend similar TED Talks
def recommend_talks(talk_title, top_n=5):
    # Find the selected TED Talk (case-insensitive)
    matches = df[
        df["title"].str.casefold() == talk_title.casefold()
    ]

    if matches.empty:
        print(f"\nTED Talk not found: {talk_title}")
        print("Please check the title and try again.")
        return

    talk_index = matches.index[0]

    # Get similarity scores for the selected talk
    scores = list(
        enumerate(similarity_matrix[talk_index])
    )

    # Sort from highest to lowest similarity
    scores.sort(key=lambda item: item[1], reverse=True)

    # Exclude the selected talk itself
    scores = [
        (index, score)
        for index, score in scores
        if index != talk_index
    ]

    print(f"\nRecommendations for: {df.iloc[talk_index]['title']}\n")

    # Display the top recommendations
    for index, score in scores[:top_n]:
        print(f"Title: {df.iloc[index]['title']}")
        print(f"Cosine similarity: {score * 100:.2f}%")
        print("-" * 50)


# 8. Test the recommendation system
recommend_talks(df.iloc[0]["title"])
recommend_talks("How to run a company with (almost) no rules")
