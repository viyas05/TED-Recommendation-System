import ast
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. PROJECT PATHS
# ============================================================
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "ted_talks_preprocessed.csv"

WORD2VEC_SIMILARITY_PATH = (
    BASE_DIR / "module4_word2vec_similarity.npy"
)

WORD2VEC_TRAIN_TITLES_PATH = (
    BASE_DIR / "module4_word2vec_train_titles.npy"
)

WORD2VEC_TEST_TITLES_PATH = (
    BASE_DIR / "module4_word2vec_test_titles.npy"
)

BERT_EMBEDDINGS_PATH = BASE_DIR / "bert_embeddings.npy"
BERT_TITLES_PATH = BASE_DIR / "bert_titles.npy"

TFIDF_RECOMMENDATIONS_PATH = (
    BASE_DIR / "module4_test_recommendations.csv"
)

HYBRID_RECOMMENDATIONS_PATH = (
    BASE_DIR / "module4_hybrid_recommendations.csv"
)

DETAIL_OUTPUT_PATH = (
    BASE_DIR / "module4_four_model_evaluation_details.csv"
)

SUMMARY_OUTPUT_PATH = (
    BASE_DIR / "module4_four_model_evaluation_summary.csv"
)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 65)
print("MODULE 4 - FOUR MODEL EVALUATION")
print("=" * 65)

df = pd.read_csv(DATASET_PATH)

required_columns = ["title", "combined_text", "tags"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Required column missing: {column}"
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

# Preserve original positions for BERT alignment.
df["_dataset_position"] = np.arange(len(df))

print("Valid TED Talks:", len(df))


# ============================================================
# 3. RECREATE MODULE 4 TRAIN-TEST SPLIT
# ============================================================

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

train_titles = train_df["title"].to_numpy()
test_titles = test_df["title"].to_numpy()

print("Training talks:", len(train_df))
print("Testing talks:", len(test_df))


# ============================================================
# 4. EXTRACT TOPIC TAGS
# ============================================================

def get_tags(value):

    if isinstance(value, list):
        parsed = value

    else:
        try:
            parsed = ast.literal_eval(str(value))

        except (ValueError, SyntaxError):
            return set()

    if not isinstance(parsed, (list, tuple, set)):
        return set()

    return {
        str(tag).strip().lower()
        for tag in parsed
        if str(tag).strip()
    }


df["_tags"] = df["tags"].apply(get_tags)

# Build a title-to-tags lookup.
tags_by_title = {}

for _, row in df.iterrows():

    title = row["title"]

    if title not in tags_by_title:
        tags_by_title[title] = row["_tags"]


# ============================================================
# 5. LOAD AND VALIDATE WORD2VEC
# ============================================================

print("\nLoading Word2Vec results...")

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

if not np.array_equal(
    word2vec_train_titles,
    train_titles
):
    raise ValueError(
        "Word2Vec training title alignment failed."
    )

if not np.array_equal(
    word2vec_test_titles,
    test_titles
):
    raise ValueError(
        "Word2Vec testing title alignment failed."
    )

print("Word2Vec alignment: PASS")


# ============================================================
# 6. LOAD AND CALCULATE BERT SIMILARITY
# ============================================================

print("\nLoading BERT embeddings...")

bert_embeddings = np.load(
    BERT_EMBEDDINGS_PATH
)

bert_titles = np.load(
    BERT_TITLES_PATH,
    allow_pickle=True
)

if not np.array_equal(
    bert_titles,
    df["title"].to_numpy()
):
    raise ValueError(
        "BERT title alignment failed."
    )

if bert_embeddings.shape[0] != len(df):
    raise ValueError(
        "BERT embedding row count mismatch."
    )

train_positions = (
    train_df["_dataset_position"].to_numpy()
)

test_positions = (
    test_df["_dataset_position"].to_numpy()
)

if not np.array_equal(
    bert_titles[train_positions],
    train_titles
):
    raise ValueError(
        "BERT training position alignment failed."
    )

if not np.array_equal(
    bert_titles[test_positions],
    test_titles
):
    raise ValueError(
        "BERT testing position alignment failed."
    )

bert_scores = cosine_similarity(
    bert_embeddings[test_positions],
    bert_embeddings[train_positions]
)

print("BERT alignment: PASS")


# ============================================================
# 7. LOAD TF-IDF AND HYBRID RESULTS
# ============================================================

print("\nLoading TF-IDF and Hybrid recommendations...")

tfidf_df = pd.read_csv(
    TFIDF_RECOMMENDATIONS_PATH
)

hybrid_df = pd.read_csv(
    HYBRID_RECOMMENDATIONS_PATH
)


def load_csv_recommendations(
    recommendation_df,
    score_column,
    model_name
):

    required = [
        "test_talk",
        "rank",
        "recommended_talk",
        score_column
    ]

    for column in required:

        if column not in recommendation_df.columns:
            raise ValueError(
                f"{model_name}: missing column {column}"
            )

    recommendation_map = {}

    for test_title in test_titles:

        group = recommendation_df[
            recommendation_df["test_talk"] == test_title
        ].sort_values("rank")

        if len(group) != 5:
            raise ValueError(
                f"{model_name}: expected five recommendations "
                f"for {test_title}"
            )

        recommendation_map[test_title] = (
            group["recommended_talk"].tolist()
        )

    return recommendation_map


tfidf_recommendations = load_csv_recommendations(
    tfidf_df,
    "similarity_score",
    "TF-IDF"
)

hybrid_recommendations = load_csv_recommendations(
    hybrid_df,
    "rrf_score",
    "Hybrid"
)


# ============================================================
# 8. GENERATE WORD2VEC AND BERT TOP-5
# ============================================================

print("\nGenerating Word2Vec and BERT top-5 recommendations...")


def generate_top5(
    similarity_matrix,
    model_name
):

    if similarity_matrix.shape != (
        len(test_df),
        len(train_df)
    ):
        raise ValueError(
            f"{model_name} similarity shape mismatch."
        )

    if not np.isfinite(similarity_matrix).all():
        raise ValueError(
            f"{model_name} contains invalid values."
        )

    recommendation_map = {}

    for i, test_title in enumerate(test_titles):

        top_indices = np.argsort(
            -similarity_matrix[i]
        )[:5]

        recommendation_map[test_title] = [
            train_titles[index]
            for index in top_indices
        ]

    return recommendation_map


word2vec_recommendations = generate_top5(
    word2vec_scores,
    "Word2Vec"
)

bert_recommendations = generate_top5(
    bert_scores,
    "BERT"
)


# ============================================================
# 9. PREPARE FOUR MODELS
# ============================================================

models = {
    "TF-IDF": tfidf_recommendations,
    "Word2Vec": word2vec_recommendations,
    "BERT": bert_recommendations,
    "Hybrid RRF": hybrid_recommendations
}
# ============================================================
# FINAL RECOMMENDATION INTEGRITY CHECK
# ============================================================

print("\n" + "=" * 65)
print("FINAL RECOMMENDATION INTEGRITY CHECK")
print("=" * 65)

train_title_set = set(train_titles)
test_title_set = set(test_titles)

assert train_title_set.isdisjoint(test_title_set), (
    "Training and testing titles overlap."
)

for model_name, recommendation_map in models.items():

    assert len(recommendation_map) == 510, (
        f"{model_name}: incorrect number of test talks."
    )

    for test_title, recommendations in recommendation_map.items():

        assert len(recommendations) == 5, (
            f"{model_name}: not exactly five recommendations."
        )

        assert len(set(recommendations)) == 5, (
            f"{model_name}: duplicate recommendations."
        )

        assert test_title not in recommendations, (
            f"{model_name}: self-recommendation detected."
        )

        assert all(
            title in train_title_set
            for title in recommendations
        ), (
            f"{model_name}: recommendation outside training set."
        )

    print(f"{model_name}: ALL CHECKS PASSED")

print("\nFINAL INTEGRITY CHECK PASSED")

# ============================================================
# 10. EVALUATION METRICS
# ============================================================

def jaccard_similarity(tags_a, tags_b):

    union = tags_a | tags_b

    if not union:
        return 0.0

    return len(tags_a & tags_b) / len(union)


def evaluate_recommendations(
    source_title,
    recommended_titles
):

    source_tags = tags_by_title.get(
        source_title,
        set()
    )

    relevance_scores = []

    recommended_tag_sets = []

    for recommended_title in recommended_titles:

        recommended_tags = tags_by_title.get(
            recommended_title,
            set()
        )

        recommended_tag_sets.append(
            recommended_tags
        )

        relevance = jaccard_similarity(
            source_tags,
            recommended_tags
        )

        relevance_scores.append(relevance)

    # Precision@5:
    # A recommendation is considered relevant when
    # it shares at least one tag with the source talk.

    relevant_count = sum(
        score > 0
        for score in relevance_scores
    )

    precision_at_5 = relevant_count / 5

    # NDCG@5:
    # Use Jaccard scores as graded relevance gains.

    dcg = sum(
        score / np.log2(rank + 1)
        for rank, score in enumerate(
            relevance_scores,
            start=1
        )
    )

    # Ideal ranking uses the five highest possible
    # tag-Jaccard scores among all training talks.

    ideal_scores = sorted(
        [
            jaccard_similarity(
                source_tags,
                tags_by_title.get(title, set())
            )
            for title in train_titles
        ],
        reverse=True
    )[:5]

    idcg = sum(
        score / np.log2(rank + 1)
        for rank, score in enumerate(
            ideal_scores,
            start=1
        )
    )

    ndcg_at_5 = (
        dcg / idcg
        if idcg > 0
        else 0.0
    )

    # Diversity@5:
    # Average pairwise tag-based dissimilarity.

    pairwise_diversity = []

    for i in range(len(recommended_tag_sets)):

        for j in range(i + 1, len(recommended_tag_sets)):

            similarity = jaccard_similarity(
                recommended_tag_sets[i],
                recommended_tag_sets[j]
            )

            pairwise_diversity.append(
                1 - similarity
            )

    diversity_at_5 = (
        float(np.mean(pairwise_diversity))
        if pairwise_diversity
        else 0.0
    )

    return {
        "Precision@5": precision_at_5,
        "NDCG@5": ndcg_at_5,
        "Mean_Tag_Jaccard": float(
            np.mean(relevance_scores)
        ),
        "Diversity@5": diversity_at_5
    }


# ============================================================
# 11. EVALUATE ALL FOUR MODELS
# ============================================================

print("\n" + "=" * 65)
print("RUNNING FOUR MODEL EVALUATION")
print("=" * 65)

detail_results = []

for model_name, recommendation_map in models.items():

    print("\nEvaluating:", model_name)

    for test_title in test_titles:

        recommended_titles = (
            recommendation_map[test_title]
        )

        if len(recommended_titles) != 5:
            raise ValueError(
                f"{model_name}: incorrect recommendation count."
            )

        metrics = evaluate_recommendations(
            test_title,
            recommended_titles
        )

        detail_results.append({
            "Model": model_name,
            "Test_Talk": test_title,
            **metrics
        })

    print(
        "Evaluated test talks:",
        len(test_titles)
    )


# ============================================================
# 12. SAVE DETAILED RESULTS
# ============================================================

details = pd.DataFrame(detail_results)

details.to_csv(
    DETAIL_OUTPUT_PATH,
    index=False
)

print("\nDetailed results saved:")
print(DETAIL_OUTPUT_PATH.name)


# ============================================================
# 13. MODEL COMPARISON SUMMARY
# ============================================================

summary = details.groupby("Model").agg(
    Evaluated_Talks=(
        "Test_Talk",
        "nunique"
    ),

    Precision_at_5=(
        "Precision@5",
        "mean"
    ),

    NDCG_at_5=(
        "NDCG@5",
        "mean"
    ),

    Mean_Tag_Jaccard=(
        "Mean_Tag_Jaccard",
        "mean"
    ),

    Diversity_at_5=(
        "Diversity@5",
        "mean"
    )
)

summary = summary.reindex([
    "TF-IDF",
    "Word2Vec",
    "BERT",
    "Hybrid RRF"
])

summary.to_csv(
    SUMMARY_OUTPUT_PATH
)


# ============================================================
# 14. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("FOUR MODEL EVALUATION SUMMARY")
print("=" * 65)

print(summary.round(4).to_string())

print("\nTotal test talks:", len(test_df))
print("Models evaluated:", len(models))
print("Total model-talk evaluations:", len(details))

print("\nEvaluation reports saved:")
print(DETAIL_OUTPUT_PATH.name)
print(SUMMARY_OUTPUT_PATH.name)

print("\nIMPORTANT:")
print("Relevance is estimated using TED topic-tag overlap.")
print("These metrics are not human-labelled relevance scores.")

print("\nFOUR MODEL EVALUATION COMPLETED SUCCESSFULLY")