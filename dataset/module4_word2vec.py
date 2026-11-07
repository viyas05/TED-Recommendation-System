
import pandas as pd
import numpy as np

from pathlib import Path
from collections import Counter

from gensim.models import Word2Vec
from gensim.utils import simple_preprocess

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import text
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

import joblib


# ==================================================
# 1. PROJECT PATHS
# ==================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

DATASET_PATH = PROJECT_DIR / "ted_talks_preprocessed.csv"

MODEL_PATH = PROJECT_DIR / "module4_word2vec.model"
VECTORIZER_PATH = PROJECT_DIR / "module4_word2vec_tfidf.pkl"

TRAIN_EMBEDDINGS_PATH = PROJECT_DIR / "module4_word2vec_train.npy"
TEST_EMBEDDINGS_PATH = PROJECT_DIR / "module4_word2vec_test.npy"

TRAIN_TITLES_PATH = PROJECT_DIR / "module4_word2vec_train_titles.npy"
TEST_TITLES_PATH = PROJECT_DIR / "module4_word2vec_test_titles.npy"

SIMILARITY_PATH = PROJECT_DIR / "module4_word2vec_similarity.npy"


# ==================================================
# 2. LOAD AND VALIDATE DATASET
# ==================================================

print("\n======================================")
print("MODULE 4 - WORD2VEC TRAINING")
print("======================================")

print("\nLoading TED Talks dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

required_columns = {"title", "combined_text"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        "Required columns are missing from the dataset."
    )

df = df.dropna(
    subset=["title", "combined_text"]
).copy()

df["title"] = df["title"].astype(str).str.strip()

df["combined_text"] = (
    df["combined_text"].astype(str).str.strip()
)

df = df[
    (df["title"] != "") &
    (df["combined_text"] != "")
].reset_index(drop=True)

if df.empty:
    raise ValueError("No valid TED Talks found.")

print("Total TED Talks:", len(df))


# ==================================================
# 3. TRAIN / TEST SPLIT
# ==================================================

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print("\nTRAIN / TEST SPLIT")

print("Training talks:", len(train_df))
print("Testing talks:", len(test_df))

if len(train_df) + len(test_df) != len(df):
    raise ValueError(
        "Train/test split validation failed."
    )

if set(train_df["title"]) & set(test_df["title"]):
    raise ValueError(
        "Train/test title overlap detected."
    )


# ==================================================
# 4. TEXT PREPROCESSING
# ==================================================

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


train_tokens = [
    preprocess_text(value)
    for value in train_df["combined_text"]
]

test_tokens = [
    preprocess_text(value)
    for value in test_df["combined_text"]
]

if not all(train_tokens):
    raise ValueError(
        "Some training talks contain no valid tokens."
    )

if not all(test_tokens):
    raise ValueError(
        "Some testing talks contain no valid tokens."
    )

print("\nTEXT PREPROCESSING")
print("Training documents:", len(train_tokens))
print("Testing documents:", len(test_tokens))


# ==================================================
# 5. TRAIN WORD2VEC ON TRAINING DATA ONLY
# ==================================================

print("\nTraining Word2Vec on training talks...")

word2vec_model = Word2Vec(
    sentences=train_tokens,
    vector_size=100,
    window=5,
    min_count=2,
    workers=1,
    sg=1,
    negative=10,
    sample=0.0001,
    epochs=30,
    seed=42
)

print("\nWORD2VEC MODEL")

print("Vocabulary size:", len(word2vec_model.wv))
print("Vector dimensions:", word2vec_model.vector_size)

if len(word2vec_model.wv) == 0:
    raise ValueError(
        "Word2Vec vocabulary is empty."
    )


# ==================================================
# 6. FIT TF-IDF ON TRAINING DATA ONLY
# ==================================================

train_texts = [
    " ".join(tokens)
    for tokens in train_tokens
]

test_texts = [
    " ".join(tokens)
    for tokens in test_tokens
]

vectorizer = TfidfVectorizer(
    lowercase=False,
    max_features=20000,
    sublinear_tf=True
)

train_tfidf = vectorizer.fit_transform(train_texts)

test_tfidf = vectorizer.transform(test_texts)

print("\nTF-IDF TRAINING")

print("Training matrix:", train_tfidf.shape)
print("Testing matrix:", test_tfidf.shape)

print(
    "Training vocabulary:",
    len(vectorizer.vocabulary_)
)


# ==================================================
# 7. GENERATE TF-IDF WEIGHTED WORD2VEC EMBEDDINGS
# ==================================================

def generate_embeddings(
    tokens_list,
    model,
    vectorizer
):

    vocabulary = vectorizer.vocabulary_
    idf_values = vectorizer.idf_

    embeddings = np.zeros(
        (len(tokens_list), model.vector_size),
        dtype=np.float32
    )

    for i, tokens in enumerate(tokens_list):

        vectors = []
        weights = []

        # Count repeated word occurrences
        word_counts = Counter(tokens)

        for word, count in word_counts.items():

            if word in vocabulary and word in model.wv:

                word_index = vocabulary[word]

                # Match sublinear_tf=True:
                # TF = 1 + log(count)
                tf_weight = 1 + np.log(count)

                # TF-IDF weight
                tfidf_weight = (
                    tf_weight * idf_values[word_index]
                )

                vectors.append(model.wv[word])

                weights.append(tfidf_weight)

        if vectors:

            embeddings[i] = np.average(
                np.asarray(vectors),
                axis=0,
                weights=np.asarray(weights)
            )

    return embeddings


print("\nGenerating weighted Word2Vec embeddings...")

train_embeddings = generate_embeddings(
    train_tokens,
    word2vec_model,
    vectorizer
)

test_embeddings = generate_embeddings(
    test_tokens,
    word2vec_model,
    vectorizer
)

print("Training embeddings:", train_embeddings.shape)
print("Testing embeddings:", test_embeddings.shape)


# ==================================================
# 8. VALIDATE EMBEDDINGS
# ==================================================

if not np.isfinite(train_embeddings).all():
    raise ValueError(
        "Invalid values in training embeddings."
    )

if not np.isfinite(test_embeddings).all():
    raise ValueError(
        "Invalid values in testing embeddings."
    )

train_norms = np.linalg.norm(
    train_embeddings,
    axis=1
)

test_norms = np.linalg.norm(
    test_embeddings,
    axis=1
)

if np.any(train_norms == 0):
    raise ValueError(
        "Zero training embeddings found."
    )

if np.any(test_norms == 0):
    raise ValueError(
        "Zero testing embeddings found."
    )

print("\nEMBEDDING VALIDATION")

print("Training embeddings: PASS")
print("Testing embeddings: PASS")
print("Finite value validation: PASS")
print("Zero vector validation: PASS")


# ==================================================
# 9. NORMALIZE EMBEDDINGS
# ==================================================

train_embeddings = normalize(
    train_embeddings,
    norm="l2"
)

test_embeddings = normalize(
    test_embeddings,
    norm="l2"
)

print("\nL2 NORMALIZATION COMPLETED")


# ==================================================
# 10. TEST-TO-TRAIN SIMILARITY
# ==================================================

similarity_matrix = cosine_similarity(
    test_embeddings,
    train_embeddings
)

print("\nWORD2VEC SIMILARITY")

print("Similarity matrix:", similarity_matrix.shape)

expected_shape = (
    len(test_df),
    len(train_df)
)

if similarity_matrix.shape != expected_shape:
    raise ValueError(
        "Word2Vec similarity matrix shape is incorrect."
    )

if not np.isfinite(similarity_matrix).all():
    raise ValueError(
        "Invalid values in similarity matrix."
    )

print("Similarity validation: PASS")


# ==================================================
# 11. SAVE MODEL AND OUTPUT FILES
# ==================================================

print("\nSaving Word2Vec model and outputs...")

word2vec_model.save(str(MODEL_PATH))

joblib.dump(
    vectorizer,
    VECTORIZER_PATH
)

np.save(
    TRAIN_EMBEDDINGS_PATH,
    train_embeddings
)

np.save(
    TEST_EMBEDDINGS_PATH,
    test_embeddings
)

np.save(
    TRAIN_TITLES_PATH,
    train_df["title"].to_numpy()
)

np.save(
    TEST_TITLES_PATH,
    test_df["title"].to_numpy()
)

np.save(
    SIMILARITY_PATH,
    similarity_matrix
)


# ==================================================
# 12. FINAL OUTPUT VALIDATION
# ==================================================

saved_train_titles = np.load(
    TRAIN_TITLES_PATH,
    allow_pickle=True
)

saved_test_titles = np.load(
    TEST_TITLES_PATH,
    allow_pickle=True
)

saved_train_embeddings = np.load(
    TRAIN_EMBEDDINGS_PATH
)

saved_test_embeddings = np.load(
    TEST_EMBEDDINGS_PATH
)

saved_similarity = np.load(
    SIMILARITY_PATH
)

if len(saved_train_titles) != len(train_df):
    raise ValueError("Saved training title count mismatch.")

if len(saved_test_titles) != len(test_df):
    raise ValueError("Saved testing title count mismatch.")

if saved_train_embeddings.shape != train_embeddings.shape:
    raise ValueError("Saved training embedding shape mismatch.")

if saved_test_embeddings.shape != test_embeddings.shape:
    raise ValueError("Saved testing embedding shape mismatch.")

if saved_similarity.shape != expected_shape:
    raise ValueError("Saved similarity matrix shape mismatch.")

if not np.array_equal(
    saved_train_titles,
    train_df["title"].to_numpy()
):
    raise ValueError("Training title alignment failed.")

if not np.array_equal(
    saved_test_titles,
    test_df["title"].to_numpy()
):
    raise ValueError("Testing title alignment failed.")


# ==================================================
# 13. FINAL SUMMARY
# ==================================================

print("\n======================================")
print("MODULE 4 WORD2VEC OUTPUTS SAVED")
print("======================================")

print("Model:", MODEL_PATH.name)
print("Vectorizer:", VECTORIZER_PATH.name)

print("Training embeddings:", saved_train_embeddings.shape)
print("Testing embeddings:", saved_test_embeddings.shape)

print("Similarity matrix:", saved_similarity.shape)

print("Training titles:", len(saved_train_titles))
print("Testing titles:", len(saved_test_titles))

print("\nFINAL VALIDATION: ALL CHECKS PASSED")

print("\nMODULE 4 WORD2VEC COMPLETED SUCCESSFULLY")
print("======================================")
