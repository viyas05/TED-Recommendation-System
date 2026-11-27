
from pathlib import Path
from collections import Counter

import joblib
import numpy as np
import pandas as pd

from gensim.models import Word2Vec
from gensim.utils import simple_preprocess

from sklearn.feature_extraction import text
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

DATASET_PATH = PROJECT_DIR / "ted_talks_preprocessed.csv"

TFIDF_MODEL_PATH = PROJECT_DIR / "module4_tfidf_vectorizer.pkl"

WORD2VEC_MODEL_PATH = PROJECT_DIR / "module4_word2vec.model"
WORD2VEC_VECTORIZER_PATH = (
    PROJECT_DIR / "module4_word2vec_tfidf.pkl"
)

BERT_EMBEDDINGS_PATH = PROJECT_DIR / "bert_embeddings.npy"
BERT_TITLES_PATH = PROJECT_DIR / "bert_titles.npy"

OUTPUT_PATH = (
    PROJECT_DIR / "module6_all_talk_recommendations.csv"
)

TOP_N = 5
RRF_K = 60

print("=" * 65)
print("MODULE 6 - ALL TALK RECOMMENDATIONS")
print("=" * 65)


# ============================================================
# 2. LOAD AND CLEAN DATASET
# ============================================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(DATASET_PATH)

df = pd.read_csv(DATASET_PATH)

required_columns = ["title", "combined_text"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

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

if len(df) != 2550:
    raise ValueError(
        f"Expected 2550 talks, found {len(df)}."
    )

if df["title"].duplicated().any():
    raise ValueError("Duplicate talk titles detected.")

df["_dataset_position"] = np.arange(len(df))

titles = df["title"].to_numpy()
texts = df["combined_text"].tolist()

n_talks = len(df)

print("Dataset validation: PASS")
print("Total talks:", n_talks)


# ============================================================
# 3. LOAD HYBRID TF-IDF MODEL
# ============================================================

print("\nLoading TF-IDF vectorizer...")

if not TFIDF_MODEL_PATH.exists():
    raise FileNotFoundError(TFIDF_MODEL_PATH)

tfidf_vectorizer = joblib.load(TFIDF_MODEL_PATH)

tfidf_matrix = tfidf_vectorizer.transform(texts)

print("TF-IDF matrix:", tfidf_matrix.shape)


# ============================================================
# 4. LOAD WORD2VEC MODEL AND VECTORIZER
# ============================================================

print("\nLoading Word2Vec model...")

if not WORD2VEC_MODEL_PATH.exists():
    raise FileNotFoundError(WORD2VEC_MODEL_PATH)

if not WORD2VEC_VECTORIZER_PATH.exists():
    raise FileNotFoundError(WORD2VEC_VECTORIZER_PATH)

word2vec_model = Word2Vec.load(
    str(WORD2VEC_MODEL_PATH)
)

word2vec_vectorizer = joblib.load(
    WORD2VEC_VECTORIZER_PATH
)

print("Word2Vec dimensions:", word2vec_model.vector_size)
print("Word2Vec vocabulary:", len(word2vec_model.wv))


# ============================================================
# 5. WORD2VEC TEXT PREPROCESSING
# ============================================================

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


all_tokens = [
    preprocess_text(value)
    for value in texts
]

if not all(all_tokens):
    raise ValueError(
        "Some talks contain no valid Word2Vec tokens."
    )

print("Word2Vec preprocessing: PASS")


# ============================================================
# 6. GENERATE TF-IDF WEIGHTED WORD2VEC EMBEDDINGS
# ============================================================

def generate_embeddings(tokens_list, model, vectorizer):

    vocabulary = vectorizer.vocabulary_
    idf_values = vectorizer.idf_

    embeddings = np.zeros(
        (len(tokens_list), model.vector_size),
        dtype=np.float32
    )

    for i, tokens in enumerate(tokens_list):

        word_counts = Counter(tokens)

        vectors = []
        weights = []

        for word, count in word_counts.items():

            if word not in vocabulary:
                continue

            if word not in model.wv:
                continue

            word_index = vocabulary[word]

            tf_weight = 1 + np.log(count)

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


print("\nGenerating Word2Vec embeddings...")

word2vec_embeddings = generate_embeddings(
    all_tokens,
    word2vec_model,
    word2vec_vectorizer
)

if not np.isfinite(word2vec_embeddings).all():
    raise ValueError("Invalid Word2Vec embedding values.")

word2vec_norms = np.linalg.norm(
    word2vec_embeddings,
    axis=1
)

if np.any(word2vec_norms == 0):
    raise ValueError("Zero Word2Vec embeddings found.")

print("Word2Vec embeddings:", word2vec_embeddings.shape)
print("Word2Vec validation: PASS")


# ============================================================
# 7. LOAD AND VALIDATE BERT EMBEDDINGS
# ============================================================

print("\nLoading BERT embeddings...")

if not BERT_EMBEDDINGS_PATH.exists():
    raise FileNotFoundError(BERT_EMBEDDINGS_PATH)

if not BERT_TITLES_PATH.exists():
    raise FileNotFoundError(BERT_TITLES_PATH)

bert_embeddings = np.load(BERT_EMBEDDINGS_PATH)

bert_titles = np.load(
    BERT_TITLES_PATH,
    allow_pickle=True
)

if bert_embeddings.shape != (n_talks, 384):
    raise ValueError(
        f"Unexpected BERT shape: {bert_embeddings.shape}"
    )

if len(bert_titles) != n_talks:
    raise ValueError("BERT title count mismatch.")

if not np.isfinite(bert_embeddings).all():
    raise ValueError("Invalid BERT embedding values.")

if not np.array_equal(bert_titles, titles):
    raise ValueError(
        "BERT title alignment failed. "
        "Check dataset order before proceeding."
    )

print("BERT embeddings:", bert_embeddings.shape)
print("BERT title alignment: PASS")


# ============================================================
# 8. GENERATE ALL-TALK HYBRID RRF RECOMMENDATIONS
# ============================================================

print("\nCalculating all-talk recommendations...")
print("This may take some time. Please wait.")

recommendation_results = []

for i in range(n_talks):

    # Calculate similarities for the current talk.
    tfidf_scores = cosine_similarity(
        tfidf_matrix[i],
        tfidf_matrix
    ).ravel()

    word2vec_scores = cosine_similarity(
        word2vec_embeddings[i:i + 1],
        word2vec_embeddings
    ).ravel()

    bert_scores = cosine_similarity(
        bert_embeddings[i:i + 1],
        bert_embeddings
    ).ravel()

    # Exclude the selected talk from its own recommendations.
    tfidf_scores[i] = -np.inf
    word2vec_scores[i] = -np.inf
    bert_scores[i] = -np.inf

    # Reciprocal Rank Fusion.
    rrf_scores = np.zeros(
        n_talks,
        dtype=np.float64
    )

    model_scores = [
        tfidf_scores,
        word2vec_scores,
        bert_scores
    ]

    for scores in model_scores:

        ranked_indices = np.argsort(-scores)

        for rank, candidate_index in enumerate(
            ranked_indices,
            start=1
        ):

            if candidate_index == i:
                continue

            rrf_scores[candidate_index] += (
                1.0 / (RRF_K + rank)
            )

    # Select top five recommendations.
    top_indices = np.argsort(-rrf_scores)[:TOP_N]

    for rank, recommended_index in enumerate(
        top_indices,
        start=1
    ):

        recommendation_results.append({
            "test_talk": titles[i],
            "recommended_talk": titles[recommended_index],
            "rank": rank,
            "rrf_score": float(
                rrf_scores[recommended_index]
            )
        })

    if (i + 1) % 100 == 0:
        print(
            f"Processed {i + 1}/{n_talks} talks"
        )


# ============================================================
# 9. CREATE AND SAVE RECOMMENDATION FILE
# ============================================================

recommendations_df = pd.DataFrame(
    recommendation_results
)

recommendations_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nRecommendation file saved:")
print(OUTPUT_PATH)


# ============================================================
# 10. FINAL VALIDATION
# ============================================================

expected_rows = n_talks * TOP_N

if len(recommendations_df) != expected_rows:
    raise ValueError("Recommendation row count mismatch.")

counts = recommendations_df.groupby(
    "test_talk"
).size()

if len(counts) != n_talks:
    raise ValueError("Some talks are missing recommendations.")

if not (counts == TOP_N).all():
    raise ValueError("Every talk must have exactly five results.")

if (
    recommendations_df["test_talk"] ==
    recommendations_df["recommended_talk"]
).any():
    raise ValueError("Self-recommendations detected.")

if recommendations_df.duplicated(
    subset=["test_talk", "recommended_talk"]
).any():
    raise ValueError("Duplicate recommendation pairs detected.")

if (recommendations_df["rrf_score"] <= 0).any():
    raise ValueError("Invalid RRF scores detected.")

if not recommendations_df["rank"].between(
    1,
    TOP_N
).all():
    raise ValueError("Invalid recommendation ranks.")

print("\n" + "=" * 65)
print("MODULE 6 VALIDATION RESULTS")
print("=" * 65)

print("Total TED Talks:", n_talks)
print("Recommendations per talk:", TOP_N)
print("Expected rows:", expected_rows)
print("Actual rows:", len(recommendations_df))
print("Self-recommendations: 0")
print("Duplicate pairs: 0")
print("Missing recommendations: 0")
print("Validation: PASS")

print("\nMODULE 6 COMPLETED SUCCESSFULLY")
