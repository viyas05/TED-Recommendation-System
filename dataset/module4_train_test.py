from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. PROJECT PATHS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

DATASET_PATH = PROJECT_DIR / "ted_talks_preprocessed.csv"

TFIDF_MODEL_PATH = PROJECT_DIR / "module4_tfidf_vectorizer.pkl"

WORD2VEC_SIMILARITY_PATH = (
    PROJECT_DIR / "module4_word2vec_similarity.npy"
)

WORD2VEC_TRAIN_TITLES_PATH = (
    PROJECT_DIR / "module4_word2vec_train_titles.npy"
)

WORD2VEC_TEST_TITLES_PATH = (
    PROJECT_DIR / "module4_word2vec_test_titles.npy"
)

BERT_EMBEDDINGS_PATH = PROJECT_DIR / "bert_embeddings.npy"
BERT_TITLES_PATH = PROJECT_DIR / "bert_titles.npy"

TFIDF_OUTPUT_PATH = PROJECT_DIR / "module4_test_recommendations.csv"
HYBRID_OUTPUT_PATH = PROJECT_DIR / "module4_hybrid_recommendations.csv"


# ============================================================
# 2. LOAD AND CLEAN DATASET
# ============================================================

print("=" * 60)
print("MODULE 4 - RECOMMENDATION ENGINE")
print("=" * 60)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

print("\nDataset loaded successfully")
print("Original TED Talks:", len(df))

required_columns = ["title", "combined_text"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Required column is missing: {column}"
        )

# Apply the same cleaning logic used by the Module 4 Word2Vec script.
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

if len(df) < 6:
    raise ValueError(
        "Not enough valid TED Talks for train-test splitting."
    )

# IMPORTANT:
# Preserve each talk's position in the cleaned full dataset.
# These positions are required to select the correct BERT embeddings.
df["_dataset_position"] = np.arange(len(df))

print("Valid TED Talks:", len(df))


# ============================================================
# 3. REPRODUCIBLE TRAIN-TEST SPLIT
# ============================================================

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

# Reset DataFrame indexes without losing original dataset positions.
train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print("\nTRAIN / TEST SPLIT")
print("Training talks:", len(train_df))
print("Testing talks:", len(test_df))
print("Total talks:", len(train_df) + len(test_df))


# ============================================================
# 4. TF-IDF TRAINING
# ============================================================

print("\n" + "=" * 60)
print("TF-IDF TRAINING")
print("=" * 60)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

# Fit only on training text.
X_train = vectorizer.fit_transform(
    train_df["combined_text"]
)

# Transform test text using the training vocabulary.
X_test = vectorizer.transform(
    test_df["combined_text"]
)

print("Training matrix:", X_train.shape)
print("Testing matrix:", X_test.shape)

similarity_scores = cosine_similarity(
    X_test,
    X_train
)

print("TF-IDF similarity matrix:", similarity_scores.shape)

joblib.dump(
    vectorizer,
    TFIDF_MODEL_PATH
)

print("TF-IDF vectorizer saved successfully")


# ============================================================
# 5. TF-IDF TOP-5 RECOMMENDATIONS
# ============================================================

print("\nGenerating TF-IDF recommendations...")

recommendation_results = []

for i in range(len(test_df)):

    scores = similarity_scores[i]

    top_indices = np.argsort(-scores)[:5]

    for rank, train_position in enumerate(
        top_indices,
        start=1
    ):

        recommendation_results.append({
            "test_talk": test_df.iloc[i]["title"],
            "rank": rank,
            "recommended_talk": (
                train_df.iloc[train_position]["title"]
            ),
            "similarity_score": round(
                float(scores[train_position]),
                4
            )
        })

recommendations_df = pd.DataFrame(
    recommendation_results
)

recommendations_df.to_csv(
    TFIDF_OUTPUT_PATH,
    index=False
)

print("\nTF-IDF RECOMMENDATION RESULTS")
print("Test talks:", len(test_df))
print("Recommendations per talk: 5")
print("Total recommendations:", len(recommendations_df))
print("Saved:", TFIDF_OUTPUT_PATH.name)

print("\nSAMPLE TF-IDF RECOMMENDATIONS")
print(recommendations_df.head(5).to_string(index=False))


# ============================================================
# 6. CHECK REQUIRED MODEL FILES
# ============================================================

print("\n" + "=" * 60)
print("LOADING MODULE 4 MODEL OUTPUTS")
print("=" * 60)

required_files = [
    WORD2VEC_SIMILARITY_PATH,
    WORD2VEC_TRAIN_TITLES_PATH,
    WORD2VEC_TEST_TITLES_PATH,
    BERT_EMBEDDINGS_PATH,
    BERT_TITLES_PATH
]

for file_path in required_files:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required model file not found: {file_path}"
        )


# ============================================================
# 7. LOAD AND VALIDATE WORD2VEC OUTPUTS
# ============================================================

word2vec_scores = np.load(
    WORD2VEC_SIMILARITY_PATH
)

word2vec_train_titles = np.load(
    WORD2VEC_TRAIN_TITLES_PATH,
    allow_pickle=True
)

word2vec_test_titles = np.load(
    WORD2VEC_TEST_TITLES_PATH,
    allow_pickle=True
)

# Validate training title alignment.
if not np.array_equal(
    word2vec_train_titles,
    train_df["title"].to_numpy()
):
    raise ValueError(
        "Word2Vec training title alignment failed. "
        "Regenerate Module 4 Word2Vec outputs."
    )

# Validate testing title alignment.
if not np.array_equal(
    word2vec_test_titles,
    test_df["title"].to_numpy()
):
    raise ValueError(
        "Word2Vec testing title alignment failed. "
        "Regenerate Module 4 Word2Vec outputs."
    )

print("Word2Vec title alignment passed")
print("Word2Vec similarity:", word2vec_scores.shape)


# ============================================================
# 8. LOAD AND VALIDATE BERT EMBEDDINGS
# ============================================================

print("\nLoading pretrained BERT embeddings...")

bert_embeddings = np.load(
    BERT_EMBEDDINGS_PATH
)

bert_titles = np.load(
    BERT_TITLES_PATH,
    allow_pickle=True
)

if bert_embeddings.ndim != 2:
    raise ValueError(
        "BERT embeddings must be a two-dimensional matrix."
    )

if bert_embeddings.shape[0] != len(df):
    raise ValueError(
        "BERT embedding row count mismatch."
    )

if not np.isfinite(bert_embeddings).all():
    raise ValueError(
        "BERT embeddings contain invalid values."
    )

if not np.array_equal(
    bert_titles,
    df["title"].to_numpy()
):
    raise ValueError(
        "BERT title alignment failed. "
        "Check the dataset order used to generate BERT embeddings."
    )

print("BERT title alignment passed")
print("BERT embedding shape:", bert_embeddings.shape)


# ============================================================
# 9. CALCULATE BERT TEST-TO-TRAIN SIMILARITY
# ============================================================

print("\nCalculating BERT similarity...")

# Use preserved positions from the cleaned full dataset.
# Do NOT use the reset DataFrame indexes here.
train_indices = train_df["_dataset_position"].to_numpy()
test_indices = test_df["_dataset_position"].to_numpy()

# Verify that the selected BERT rows belong to the correct talks.
if not np.array_equal(
    bert_titles[train_indices],
    train_df["title"].to_numpy()
):
    raise ValueError(
        "BERT training position alignment failed."
    )

if not np.array_equal(
    bert_titles[test_indices],
    test_df["title"].to_numpy()
):
    raise ValueError(
        "BERT testing position alignment failed."
    )

print("BERT training position alignment passed")
print("BERT testing position alignment passed")

bert_scores = cosine_similarity(
    bert_embeddings[test_indices],
    bert_embeddings[train_indices]
)

print("BERT similarity matrix:", bert_scores.shape)


# ============================================================
# 10. THREE-MODEL VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("THREE-MODEL VALIDATION")
print("=" * 60)

expected_shape = (
    len(test_df),
    len(train_df)
)

model_matrices = [
    ("TF-IDF", similarity_scores),
    ("Word2Vec", word2vec_scores),
    ("BERT", bert_scores)
]

for model_name, scores in model_matrices:

    if scores.shape != expected_shape:
        raise ValueError(
            f"{model_name} shape mismatch. "
            f"Expected {expected_shape}, got {scores.shape}"
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            f"{model_name} contains invalid values."
        )

    print(
        f"{model_name} validation passed:",
        scores.shape
    )

print("\nTHREE-MODEL VALIDATION PASSED")


# ============================================================
# 11. HYBRID RECOMMENDATION USING RRF
# ============================================================

print("\n" + "=" * 60)
print("HYBRID RECOMMENDATION ENGINE")
print("=" * 60)

print("Models: TF-IDF + Word2Vec + BERT")

k = 60

hybrid_results = []

for i in range(len(test_df)):

    model_scores = [
        similarity_scores[i],
        word2vec_scores[i],
        bert_scores[i]
    ]

    rrf_scores = np.zeros(
        len(train_df),
        dtype=np.float64
    )

    # Reciprocal Rank Fusion.
    for scores in model_scores:

        ranked_indices = np.argsort(-scores)

        for rank, train_position in enumerate(
            ranked_indices,
            start=1
        ):

            rrf_scores[train_position] += (
                1.0 / (k + rank)
            )

    top_indices = np.argsort(-rrf_scores)[:5]

    for rank, train_position in enumerate(
        top_indices,
        start=1
    ):

        hybrid_results.append({
            "test_talk": test_df.iloc[i]["title"],
            "rank": rank,
            "recommended_talk": (
                train_df.iloc[train_position]["title"]
            ),
            "rrf_score": round(
                float(rrf_scores[train_position]),
                6
            )
        })


# ============================================================
# 12. SAVE HYBRID RECOMMENDATIONS
# ============================================================

hybrid_df = pd.DataFrame(
    hybrid_results
)

hybrid_df.to_csv(
    HYBRID_OUTPUT_PATH,
    index=False
)

print("\nHYBRID RECOMMENDATION RESULTS")
print("Models combined: TF-IDF + Word2Vec + BERT")
print("Fusion method: Reciprocal Rank Fusion")
print("RRF constant:", k)
print("Training talks:", len(train_df))
print("Testing talks:", len(test_df))
print("Recommendations per talk: 5")
print("Total recommendations:", len(hybrid_df))
print("Saved:", HYBRID_OUTPUT_PATH.name)

print("\nHYBRID SAMPLE")
print(hybrid_df.head(5).to_string(index=False))


# ============================================================
# 13. FINAL STRUCTURAL VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("FINAL RECOMMENDATION VALIDATION")
print("=" * 60)

expected_recommendations = len(test_df) * 5

if len(hybrid_df) != expected_recommendations:
    raise ValueError(
        "Incorrect total number of hybrid recommendations."
    )

if hybrid_df.isnull().any().any():
    raise ValueError(
        "Hybrid recommendations contain missing values."
    )

if hybrid_df.duplicated(
    subset=["test_talk", "recommended_talk"]
).any():
    raise ValueError(
        "Duplicate recommendation pairs detected."
    )

if not hybrid_df["rank"].between(1, 5).all():
    raise ValueError(
        "Invalid recommendation ranks detected."
    )

if not (hybrid_df["rrf_score"] > 0).all():
    raise ValueError(
        "Invalid RRF scores detected."
    )

recommendation_counts = (
    hybrid_df.groupby("test_talk").size()
)

if not (recommendation_counts == 5).all():
    raise ValueError(
        "Some test talks do not have exactly five recommendations."
    )

# Verify there are no recommendations from the same dataset position.
# This is safer than comparing titles, which may not always be unique.
test_positions = set(test_indices)
train_positions = set(train_indices)

if test_positions.intersection(train_positions):
    raise ValueError(
        "Training and testing datasets contain overlapping talks."
    )

print("Total recommendations:", len(hybrid_df))
print("Exactly five per test talk: True")
print("Missing values: 0")
print("Duplicate recommendation pairs: 0")
print("Training/testing overlap: 0")
print("Valid ranks: True")
print("Positive RRF scores: True")

print("\nMODULE 4 HYBRID ENGINE COMPLETED SUCCESSFULLY")