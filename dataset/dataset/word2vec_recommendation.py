
import pandas as pd
import numpy as np

from pathlib import Path
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import text
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


# ==================================================
# 1. PROJECT PATHS
# ==================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent

DATASET_PATH = PROJECT_DIR / "ted_talks_preprocessed.csv"

MODEL_PATH = PROJECT_DIR / "word2vec_model.model"
EMBEDDINGS_PATH = PROJECT_DIR / "word2vec_embeddings.npy"
TITLES_PATH = PROJECT_DIR / "word2vec_titles.npy"
SIMILARITY_PATH = PROJECT_DIR / "word2vec_similarity.npy"


# ==================================================
# 2. LOAD DATASET
# ==================================================

print("\nLoading TED Talks dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(DATASET_PATH)

df = pd.read_csv(DATASET_PATH)

required_columns = ["title", "combined_text"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

df["title"] = df["title"].fillna("").astype(str)
df["combined_text"] = df["combined_text"].fillna("").astype(str)

df = df.reset_index(drop=True)

if df.empty:
    raise ValueError("Dataset is empty.")

if df["title"].str.strip().eq("").any():
    raise ValueError("Empty TED Talk titles found.")

texts = df["combined_text"].tolist()

print("Dataset loaded successfully!")
print("Number of TED Talks:", len(df))


# ==================================================
# 3. TEXT PREPROCESSING
# ==================================================

print("\nPreprocessing TED Talks...")

stop_words = set(text.ENGLISH_STOP_WORDS)

def preprocess_text(content):

    tokens = simple_preprocess(
        str(content),
        deacc=True,
        min_len=2,
        max_len=30
    )

    return [
        word for word in tokens
        if word not in stop_words
    ]


sentences = [
    preprocess_text(content)
    for content in texts
]

valid_tokens = sum(bool(tokens) for tokens in sentences)

print("Preprocessing completed!")
print("Talks containing tokens:", valid_tokens)
print("Empty-token talks:", len(df) - valid_tokens)

if valid_tokens == 0:
    raise ValueError("No valid tokens found.")


# ==================================================
# 4. TRAIN WORD2VEC SKIP-GRAM
# ==================================================

print("\nTraining Word2Vec model...")

word2vec_model = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=2,
    workers=4,
    sg=1,
    negative=10,
    sample=0.0001,
    epochs=30,
    seed=42
)

print("Word2Vec training completed!")
print("Vocabulary size:", len(word2vec_model.wv))
print("Vector dimensions:", word2vec_model.vector_size)


# ==================================================
# 5. GENERATE TF-IDF WEIGHTS
# ==================================================

print("\nGenerating TF-IDF weights...")

processed_texts = [
    " ".join(tokens)
    for tokens in sentences
]

tfidf_vectorizer = TfidfVectorizer(
    lowercase=False,
    max_features=20000,
    sublinear_tf=True
)

tfidf_matrix = tfidf_vectorizer.fit_transform(
    processed_texts
)

vocabulary = tfidf_vectorizer.vocabulary_
idf_values = tfidf_vectorizer.idf_

print("TF-IDF matrix shape:", tfidf_matrix.shape)


# ==================================================
# 6. GENERATE WEIGHTED WORD2VEC EMBEDDINGS
# ==================================================

print("\nGenerating weighted TED Talk embeddings...")

number_of_talks = len(df)
vector_size = word2vec_model.vector_size

talk_embeddings = np.zeros(
    (number_of_talks, vector_size),
    dtype=np.float32
)

for talk_index, tokens in enumerate(sentences):

    token_vectors = []
    token_weights = []

    for word in set(tokens):

        if (
            word in vocabulary
            and word in word2vec_model.wv
        ):

            word_index = vocabulary[word]
            weight = idf_values[word_index]

            token_vectors.append(
                word2vec_model.wv[word]
            )

            token_weights.append(weight)

    if token_vectors:

        weighted_vector = np.average(
            np.asarray(token_vectors),
            axis=0,
            weights=np.asarray(token_weights)
        )

        talk_embeddings[talk_index] = weighted_vector


# ==================================================
# 7. VALIDATE EMBEDDINGS
# ==================================================

print("\nValidating embeddings...")

if talk_embeddings.shape != (
    number_of_talks,
    vector_size
):
    raise ValueError("Incorrect embedding matrix shape.")

if not np.isfinite(talk_embeddings).all():
    raise ValueError("Non-finite embedding values found.")

embedding_norms = np.linalg.norm(
    talk_embeddings,
    axis=1
)

zero_indices = np.where(embedding_norms == 0)[0]

if len(zero_indices) > 0:
    raise ValueError(
        f"{len(zero_indices)} talks have zero embeddings. "
        "Check their text or vocabulary coverage."
    )

print("Embedding validation successful!")
print("Embedding matrix shape:", talk_embeddings.shape)
print("Minimum embedding norm:", float(embedding_norms.min()))
print("Maximum embedding norm:", float(embedding_norms.max()))


# ==================================================
# 8. NORMALIZE EMBEDDINGS
# ==================================================

print("\nNormalizing embeddings...")

talk_embeddings = normalize(
    talk_embeddings,
    norm="l2"
).astype(np.float32)

print("Embedding normalization completed!")


# ==================================================
# 9. SAVE MODEL AND EMBEDDINGS
# ==================================================

print("\nSaving Word2Vec outputs...")

word2vec_model.save(str(MODEL_PATH))

np.save(
    EMBEDDINGS_PATH,
    talk_embeddings
)

np.save(
    TITLES_PATH,
    df["title"].to_numpy(dtype=str)
)

print("Model saved:", MODEL_PATH)
print("Embeddings saved:", EMBEDDINGS_PATH)
print("Titles saved:", TITLES_PATH)


# ==================================================
# 10. CALCULATE COSINE SIMILARITY
# ==================================================

print("\nCalculating cosine similarity...")

similarity_matrix = cosine_similarity(
    talk_embeddings
)

np.save(
    SIMILARITY_PATH,
    similarity_matrix
)

print("Similarity matrix created!")
print("Similarity matrix shape:", similarity_matrix.shape)


# ==================================================
# 11. SIMILARITY DIAGNOSTICS
# ==================================================

print("\n========== SIMILARITY DIAGNOSTICS ==========")

upper_indices = np.triu_indices(
    number_of_talks,
    k=1
)

valid_scores = similarity_matrix[upper_indices]

print("Minimum similarity:", round(float(valid_scores.min()), 4))
print("Maximum similarity:", round(float(valid_scores.max()), 4))
print("Mean similarity:", round(float(valid_scores.mean()), 4))
print("Standard deviation:", round(float(valid_scores.std()), 4))

print("\nSimilarity percentiles:")

for percentile in [10, 25, 50, 75, 90, 95, 99]:

    print(
        f"{percentile}th percentile:",
        round(
            float(np.percentile(valid_scores, percentile)),
            4
        )
    )


# ==================================================
# 12. RECOMMENDATION FUNCTION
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

    talk_index = int(matches.index[0])

    scores = similarity_matrix[talk_index].copy()

    # Exclude the selected talk
    scores[talk_index] = -np.inf

    top_indices = np.argsort(scores)[::-1][:top_n]

    print("\n======================================")
    print("WORD2VEC RECOMMENDATIONS")
    print("======================================")

    print("Selected TED Talk:", df.iloc[talk_index]["title"])

    for rank, index in enumerate(top_indices, start=1):

        print(f"\nRank: {rank}")
        print("Title:", df.iloc[index]["title"])

        print(
            "Cosine similarity:",
            f"{scores[index] * 100:.2f}%"
        )

        print("-" * 50)


# ==================================================
# 13. INTERACTIVE RECOMMENDATION SYSTEM
# ==================================================

def main():

    print("\n======================================")
    print("TED TALKS WORD2VEC RECOMMENDATION")
    print("======================================")

    print("Model: Word2Vec Skip-gram")
    print("Embedding method: TF-IDF Weighted Word2Vec")
    print("Vector dimensions:", vector_size)
    print("Number of TED Talks:", number_of_talks)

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

        recommend_talks(
            user_title,
            top_n=5
        )


# ==================================================
# 14. PROGRAM EXECUTION
# ==================================================

if __name__ == "__main__":

    main()

    print("\nWord2Vec recommendation process completed!")
