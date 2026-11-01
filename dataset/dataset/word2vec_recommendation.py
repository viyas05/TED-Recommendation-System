

import pandas as pd
import numpy as np

from pathlib import Path
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from sklearn.metrics.pairwise import cosine_similarity


# ==================================================
# 1. PROJECT PATHS
# ==================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent

DATASET_PATH = PROJECT_DIR / "ted_talks_preprocessed.csv"

MODEL_PATH = PROJECT_DIR / "word2vec_model.model"

EMBEDDINGS_PATH = PROJECT_DIR / "word2vec_embeddings.npy"

TITLES_PATH = PROJECT_DIR / "word2vec_titles.npy"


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

# Preserve all rows and original order
df["title"] = df["title"].fillna("").astype(str)

df["combined_text"] = (
    df["combined_text"].fillna("").astype(str)
)

if len(df) == 0:
    raise ValueError("Dataset is empty.")

texts = df["combined_text"].tolist()

print("Dataset loaded successfully!")
print("Number of TED Talks:", len(df))


# ==================================================
# 3. TOKENIZATION
# ==================================================

print("\nTokenizing TED Talks...")

sentences = [
    simple_preprocess(text, deacc=True)
    for text in texts
]

valid_tokens = sum(bool(tokens) for tokens in sentences)

print("Tokenization completed!")
print("Talks containing tokens:", valid_tokens)
print("Empty-token talks:", len(df) - valid_tokens)


# ==================================================
# 4. TRAIN WORD2VEC SKIP-GRAM MODEL
# ==================================================

print("\nTraining Word2Vec model...")

word2vec_model = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=2,
    workers=4,
    sg=1,
    epochs=20,
    seed=42
)

print("Word2Vec training completed!")


# ==================================================
# 5. GENERATE TED TALK EMBEDDINGS
# ==================================================

def get_talk_vector(tokens):

    word_vectors = [
        word2vec_model.wv[word]
        for word in tokens
        if word in word2vec_model.wv
    ]

    if not word_vectors:
        return np.zeros(
            word2vec_model.vector_size,
            dtype=np.float32
        )

    return np.mean(
        word_vectors,
        axis=0
    ).astype(np.float32)


print("\nGenerating TED Talk embeddings...")

talk_embeddings = np.vstack([
    get_talk_vector(tokens)
    for tokens in sentences
])


# ==================================================
# 6. VALIDATE EMBEDDINGS
# ==================================================

if talk_embeddings.ndim != 2:
    raise ValueError("Embedding matrix must be 2D.")

if talk_embeddings.shape[0] != len(df):
    raise ValueError(
        "Embedding count does not match dataset rows!"
    )

if talk_embeddings.shape[1] != 100:
    raise ValueError(
        "Unexpected Word2Vec dimensions!"
    )

if not np.isfinite(talk_embeddings).all():
    raise ValueError(
        "Embeddings contain invalid values!"
    )

print("\nEmbedding validation successful!")

print("Embedding matrix shape:", talk_embeddings.shape)


# ==================================================
# 7. SAVE MODEL, EMBEDDINGS AND TITLES
# ==================================================

word2vec_model.save(str(MODEL_PATH))

np.save(
    EMBEDDINGS_PATH,
    talk_embeddings
)

# Save titles in exactly the same row order
np.save(
    TITLES_PATH,
    df["title"].to_numpy(dtype=str)
)

print("\nFiles saved successfully!")

print("Model:", MODEL_PATH)
print("Embeddings:", EMBEDDINGS_PATH)
print("Titles:", TITLES_PATH)


# ==================================================
# 8. CALCULATE COSINE SIMILARITY
# ==================================================

print("\nCalculating cosine similarity...")

similarity_matrix = cosine_similarity(
    talk_embeddings
)

print("Similarity matrix created!")

print("Similarity matrix shape:", similarity_matrix.shape)


# ==================================================
# 9. RECOMMENDATION FUNCTION
# ==================================================

def recommend_talks(talk_title, top_n=5):

    matches = df[
        df["title"].str.strip().str.casefold()
        == talk_title.strip().casefold()
    ]

    if matches.empty:
        print("\nTED Talk not found:", talk_title)
        print("Please enter an exact TED Talk title.")
        return

    talk_index = matches.index[0]

    scores = similarity_matrix[talk_index].copy()

    # Exclude the selected TED Talk
    scores[talk_index] = -1

    top_indices = np.argsort(scores)[::-1][:top_n]

    print("\n======================================")
    print("WORD2VEC RECOMMENDATIONS")
    print("======================================")

    print("Selected TED Talk:", df.iloc[talk_index]["title"])

    for index in top_indices:

        print("\nTitle:", df.iloc[index]["title"])

        print(
            "Cosine similarity:",
            f"{scores[index] * 100:.2f}%"
        )

        print("-" * 50)


# ==================================================
# 10. INTERACTIVE RECOMMENDATION SYSTEM
# ==================================================

def main():

    print("\n======================================")
    print("TED TALKS WORD2VEC RECOMMENDATION")
    print("======================================")

    print("Model: Word2Vec Skip-gram")
    print("Vector dimensions:", word2vec_model.vector_size)
    print("Number of TED Talks:", len(df))

    print("\nEnter an exact TED Talk title.")
    print("Type 'exit' to close the program.")

    while True:

        user_title = input(
            "\nEnter TED Talk title: "
        ).strip()

        if user_title.casefold() == "exit":
            print("\nThank you for using Word2Vec!")
            break

        if not user_title:
            print("Please enter a title.")
            continue

        recommend_talks(user_title, top_n=5)


# ==================================================
# 11. PROGRAM EXECUTION
# ==================================================

if __name__ == "__main__":

    main()

    print("\nWord2Vec recommendation process completed!")
