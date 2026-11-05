
import pandas as pd
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ==================================================
# 1. PROJECT PATHS
# ==================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

DATASET_PATH = PROJECT_DIR / "ted_talks_preprocessed.csv"
MODEL_PATH = PROJECT_DIR / "bert_embeddings.npy"
TITLES_PATH = PROJECT_DIR / "bert_titles.npy"


# ==================================================
# 2. LOAD DATASET
# ==================================================

print("\nLoading TED Talks dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

required_columns = ["title", "combined_text"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

# Preserve dataset row order
df["title"] = df["title"].fillna("").astype(str)
df["combined_text"] = (
    df["combined_text"].fillna("").astype(str)
)

# Do not remove rows.
texts = df["combined_text"].tolist()

if len(texts) == 0:
    raise ValueError("Dataset is empty.")

if not any(text.strip() for text in texts):
    raise ValueError("No valid TED Talk text found.")

print("Dataset loaded successfully!")
print("Total TED Talks:", len(df))


# ==================================================
# 3. LOAD BERT-BASED SENTENCE TRANSFORMER
# ==================================================

print("\nLoading sentence embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded successfully!")


# ==================================================
# 4. GENERATE TEXT EMBEDDINGS
# ==================================================

print("\nGenerating contextual embeddings...")

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("\nEmbeddings generated successfully!")


# ==================================================
# 5. VALIDATE EMBEDDINGS
# ==================================================

if embeddings.ndim != 2:
    raise ValueError("Embeddings must be a 2D matrix.")

if embeddings.shape[0] != len(df):
    raise ValueError(
        "Embedding count does not match dataset rows!"
    )

if embeddings.shape[1] != 384:
    raise ValueError(
        f"Expected 384 dimensions, got {embeddings.shape[1]}"
    )

if not np.isfinite(embeddings).all():
    raise ValueError("Embeddings contain invalid values.")

print("\nEmbedding validation successful!")
print("Embedding matrix shape:", embeddings.shape)


# ==================================================
# 6. SAVE EMBEDDINGS AND TITLE MAPPING
# ==================================================

# Preserve exact title order corresponding to embeddings
titles = df["title"].to_numpy(dtype=str)

# Validate title alignment
if len(titles) != embeddings.shape[0]:
    raise ValueError(
        "Title count does not match embedding count!"
    )

# Save embeddings
np.save(MODEL_PATH, embeddings)

# Save corresponding titles
np.save(TITLES_PATH, titles)

print("\nBERT embeddings and titles saved successfully!")
print("Embedding location:", MODEL_PATH)
print("Title mapping location:", TITLES_PATH)
print("Number of titles:", len(titles))


# ==================================================
# 7. CALCULATE COSINE SIMILARITY
# ==================================================

print("\nCalculating cosine similarity...")

similarity_matrix = cosine_similarity(embeddings)

print("Similarity matrix generated successfully!")
print("Similarity matrix shape:", similarity_matrix.shape)


# ==================================================
# 8. RECOMMENDATION FUNCTION
# ==================================================

def recommend_talks(query, top_n=5):

    query = query.strip()

    if not query:
        print("Please enter a valid search query.")
        return

    # Generate embedding for search query
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Calculate similarity with all TED Talks
    scores = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    # Identify exact title match
    matches = df[
        df["title"].str.casefold() == query.casefold()
    ]

    excluded_indices = set(matches.index.tolist())

    # Sort recommendations by similarity
    ranked_indices = np.argsort(scores)[::-1]

    print("\n======================================")
    print("BERT TED TALKS RECOMMENDATIONS")
    print("======================================")

    print("Search Query:", query)

    count = 0

    for index in ranked_indices:

        # Exclude the original TED Talk
        if index in excluded_indices:
            continue

        title = df.iloc[index]["title"]
        percentage = float(scores[index]) * 100

        print("\nTitle:", title)
        print(f"Cosine Similarity: {percentage:.2f}%")
        print("-" * 50)

        count += 1

        if count >= top_n:
            break

    if count == 0:
        print("No recommendations available.")


# ==================================================
# 9. INTERACTIVE RECOMMENDATION SYSTEM
# ==================================================

def main():

    print("\n======================================")
    print("BERT TED TALKS RECOMMENDATION SYSTEM")
    print("======================================")

    print("Model: all-MiniLM-L6-v2")
    print("Embedding dimensions: 384")
    print("Number of TED Talks:", len(df))

    print("\nEnter a TED Talk title or search query.")
    print("Type 'exit' to close the program.")

    while True:

        user_input = input(
            "\nEnter TED Talk title: "
        ).strip()

        if user_input.casefold() == "exit":
            print("\nThank you for using the system!")
            break

        if not user_input:
            print("Please enter a title or query.")
            continue

        recommend_talks(user_input, top_n=5)


# ==================================================
# 10. PROGRAM EXECUTION
# ==================================================

if __name__ == "__main__":
    main()

    print("\nBERT recommendation process completed!")
