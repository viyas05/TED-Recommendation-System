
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
    BASE_DIR / "module5_evaluation_details.csv"
)

SUMMARY_OUTPUT_PATH = (
    BASE_DIR / "module5_evaluation_summary.csv"
)


# ============================================================
# 2. CHECK REQUIRED FILES
# ============================================================

print("=" * 70)
print("MODULE 5 - EVALUATION METRICS")
print("=" * 70)

required_files = [
    DATASET_PATH,
    WORD2VEC_SIMILARITY_PATH,
    WORD2VEC_TRAIN_TITLES_PATH,
    WORD2VEC_TEST_TITLES_PATH,
    BERT_EMBEDDINGS_PATH,
    BERT_TITLES_PATH,
    TFIDF_RECOMMENDATIONS_PATH,
    HYBRID_RECOMMENDATIONS_PATH
]

for file_path in required_files:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

print("Required input files: PASS")


# ============================================================
# 3. LOAD AND VALIDATE DATASET
# ============================================================

df = pd.read_csv(DATASET_PATH)

required_columns = [
    "title",
    "combined_text",
    "tags"
]

for column in required_columns:

    if column not in df.columns:
        raise ValueError(
            f"Required dataset column missing: {column}"
        )

df = df.dropna(
    subset=["title", "combined_text"]
).copy()

df["title"] = (
    df["title"].astype(str).str.strip()
)

df["combined_text"] = (
    df["combined_text"].astype(str).str.strip()
)

df = df[
    (df["title"] != "") &
    (df["combined_text"] != "")
].copy()

df = df.reset_index(drop=True)

# Preserve original dataset positions for BERT.
df["_dataset_position"] = np.arange(len(df))

if df["title"].duplicated().any():
    raise ValueError(
        "Duplicate titles detected."
    )

print("Valid TED Talks:", len(df))


# ============================================================
# 4. RECREATE MODULE 4 TRAIN-TEST SPLIT
# ============================================================

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

# Reset indexes for convenient DataFrame operations.
# Original dataset positions remain preserved in the
# _dataset_position column.

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

train_titles = train_df["title"].to_numpy()
test_titles = test_df["title"].to_numpy()

print("Training talks:", len(train_df))
print("Testing talks:", len(test_df))

if len(train_df) != 2040 or len(test_df) != 510:
    raise ValueError(
        "Unexpected train-test split dimensions."
    )

if not set(train_titles).isdisjoint(set(test_titles)):
    raise ValueError(
        "Training and testing titles overlap."
    )


# ============================================================
# 5. EXTRACT TOPIC TAGS
# ============================================================

def get_tags(value):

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

tags_by_title = dict(
    zip(df["title"], df["_tags"])
)

train_tags = [
    tags_by_title[title]
    for title in train_titles
]

test_tags = [
    tags_by_title[title]
    for title in test_titles
]

print("Topic tag extraction: PASS")


# ============================================================
# 6. LOAD AND VALIDATE WORD2VEC
# ============================================================

print("\nLoading Word2Vec similarity results...")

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

expected_word2vec_shape = (
    len(test_df),
    len(train_df)
)

if word2vec_scores.shape != expected_word2vec_shape:
    raise ValueError(
        "Word2Vec similarity matrix shape mismatch."
    )

if not np.isfinite(word2vec_scores).all():
    raise ValueError(
        "Word2Vec similarity matrix contains invalid values."
    )

print("Word2Vec alignment: PASS")


# ============================================================
# 7. LOAD AND VALIDATE BERT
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

# IMPORTANT:
# Use original dataset positions, NOT reset DataFrame indexes.

train_positions = (
    train_df["_dataset_position"].to_numpy()
)

test_positions = (
    test_df["_dataset_position"].to_numpy()
)

# Validate actual training positions.

if not np.array_equal(
    bert_titles[train_positions],
    train_titles
):
    raise ValueError(
        "BERT training position alignment failed."
    )

# Validate actual testing positions.

if not np.array_equal(
    bert_titles[test_positions],
    test_titles
):
    raise ValueError(
        "BERT testing position alignment failed."
    )

# Calculate test-to-training BERT cosine similarity.

bert_scores = cosine_similarity(
    bert_embeddings[test_positions],
    bert_embeddings[train_positions]
)

if bert_scores.shape != (
    len(test_df),
    len(train_df)
):
    raise ValueError(
        "BERT similarity matrix shape mismatch."
    )

if not np.isfinite(bert_scores).all():
    raise ValueError(
        "BERT similarity matrix contains invalid values."
    )

print("BERT title alignment: PASS")
print("BERT training position alignment: PASS")
print("BERT testing position alignment: PASS")
print("BERT similarity calculation: PASS")


# ============================================================
# 8. LOAD TF-IDF AND HYBRID RECOMMENDATIONS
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

    required_columns = [
        "test_talk",
        "rank",
        "recommended_talk",
        score_column
    ]

    for column in required_columns:

        if column not in recommendation_df.columns:
            raise ValueError(
                f"{model_name}: missing column {column}"
            )

    recommendation_map = {}

    if recommendation_df["test_talk"].isna().any():
        raise ValueError(
            f"{model_name}: missing test talk titles."
        )

    if recommendation_df["recommended_talk"].isna().any():
        raise ValueError(
            f"{model_name}: missing recommended titles."
        )

    for test_title in test_titles:

        group = recommendation_df[
            recommendation_df["test_talk"] == test_title
        ].copy()

        group["rank"] = pd.to_numeric(
            group["rank"],
            errors="raise"
        )

        group = group.sort_values("rank")

        if len(group) != 5:
            raise ValueError(
                f"{model_name}: expected five recommendations "
                f"for {test_title}"
            )

        if group["rank"].tolist() != [1, 2, 3, 4, 5]:
            raise ValueError(
                f"{model_name}: invalid recommendation ranks."
            )

        recommendation_map[test_title] = (
            group["recommended_talk"].tolist()
        )

    if len(recommendation_df) != len(test_titles) * 5:
        raise ValueError(
            f"{model_name}: unexpected total recommendation rows."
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
    "Hybrid RRF"
)


# ============================================================
# 9. GENERATE WORD2VEC AND BERT TOP-5
# ============================================================

def generate_top5(similarity_matrix):

    recommendation_map = {}

    for i, test_title in enumerate(test_titles):

        top_indices = np.argsort(
            -similarity_matrix[i],
            kind="stable"
        )[:5]

        recommendation_map[test_title] = [
            train_titles[index]
            for index in top_indices
        ]

    return recommendation_map


word2vec_recommendations = generate_top5(
    word2vec_scores
)

bert_recommendations = generate_top5(
    bert_scores
)


# ============================================================
# 10. PREPARE FOUR MODELS
# ============================================================

models = {
    "TF-IDF": tfidf_recommendations,
    "Word2Vec": word2vec_recommendations,
    "BERT": bert_recommendations,
    "Hybrid RRF": hybrid_recommendations
}


# ============================================================
# 11. RECOMMENDATION INTEGRITY VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("RECOMMENDATION INTEGRITY VALIDATION")
print("=" * 70)

train_title_set = set(train_titles)

for model_name, recommendation_map in models.items():

    if len(recommendation_map) != len(test_titles):
        raise ValueError(
            f"{model_name}: incorrect number of test talks."
        )

    for test_title, recommendations in recommendation_map.items():

        if len(recommendations) != 5:
            raise ValueError(
                f"{model_name}: incorrect recommendation count."
            )

        if len(set(recommendations)) != 5:
            raise ValueError(
                f"{model_name}: duplicate recommendations."
            )

        if test_title in recommendations:
            raise ValueError(
                f"{model_name}: self-recommendation detected."
            )

        if not all(
            title in train_title_set
            for title in recommendations
        ):
            raise ValueError(
                f"{model_name}: recommendation outside training set."
            )

    print(f"{model_name}: PASS")


# ============================================================
# 12. EVALUATION METRIC FUNCTIONS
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

    source_tags = tags_by_title[source_title]

    relevance_scores = []

    binary_relevance = []

    recommended_tag_sets = []

    # --------------------------------------------------------
    # Calculate recommendation relevance
    # --------------------------------------------------------

    for recommended_title in recommended_titles:

        recommended_tags = tags_by_title[recommended_title]

        jaccard_score = jaccard_similarity(
            source_tags,
            recommended_tags
        )

        relevance_scores.append(jaccard_score)

        binary_relevance.append(
            1 if jaccard_score > 0 else 0
        )

        recommended_tag_sets.append(
            recommended_tags
        )

    # --------------------------------------------------------
    # Calculate total relevant training talks
    # --------------------------------------------------------

    total_relevant = sum(
        1
        for candidate_tags in train_tags
        if source_tags & candidate_tags
    )

    if total_relevant == 0:
        raise ValueError(
            f"No relevant training talks found for {source_title}"
        )

    # --------------------------------------------------------
    # Precision@5
    # --------------------------------------------------------

    relevant_retrieved = sum(binary_relevance)

    precision_at_5 = (
        relevant_retrieved / 5
    )

    # --------------------------------------------------------
    # Recall@5
    # --------------------------------------------------------

    recall_at_5 = (
        relevant_retrieved / total_relevant
    )

    # --------------------------------------------------------
    # AP@5
    # --------------------------------------------------------

    precision_at_k = []

    relevant_so_far = 0

    for rank, relevance in enumerate(
        binary_relevance,
        start=1
    ):

        if relevance == 1:
            relevant_so_far += 1

        precision_at_k.append(
            relevant_so_far / rank
        )

    average_precision_at_5 = (
        sum(
            precision_at_k[rank] * binary_relevance[rank]
            for rank in range(5)
        )
        / min(5, total_relevant)
    )

    # --------------------------------------------------------
    # NDCG@5 - Graded Jaccard relevance
    # --------------------------------------------------------

    dcg = sum(
        score / np.log2(rank + 1)
        for rank, score in enumerate(
            relevance_scores,
            start=1
        )
    )

    ideal_scores = sorted(
        [
            jaccard_similarity(
                source_tags,
                candidate_tags
            )
            for candidate_tags in train_tags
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

    # --------------------------------------------------------
    # Mean Tag Jaccard
    # --------------------------------------------------------

    mean_tag_jaccard = float(
        np.mean(relevance_scores)
    )

    # --------------------------------------------------------
    # Diversity@5
    # --------------------------------------------------------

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

    diversity_at_5 = float(
        np.mean(pairwise_diversity)
    )

    return {
        "Relevant_Training_Talks": total_relevant,
        "Relevant_Retrieved_At_5": relevant_retrieved,
        "Precision@5": precision_at_5,
        "Recall@5": recall_at_5,
        "AP@5": average_precision_at_5,
        "NDCG@5": ndcg_at_5,
        "Mean_Tag_Jaccard": mean_tag_jaccard,
        "Diversity@5": diversity_at_5
    }


# ============================================================
# 13. EVALUATE ALL FOUR MODELS
# ============================================================

print("\n" + "=" * 70)
print("RUNNING MODULE 5 EVALUATION")
print("=" * 70)

detail_results = []

for model_name, recommendation_map in models.items():

    print("\nEvaluating:", model_name)

    for test_title in test_titles:

        recommended_titles = (
            recommendation_map[test_title]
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
# 14. SAVE DETAILED EVALUATION RESULTS
# ============================================================

details = pd.DataFrame(detail_results)

details.to_csv(
    DETAIL_OUTPUT_PATH,
    index=False
)

print("\nDetailed results saved:")
print(DETAIL_OUTPUT_PATH.name)


# ============================================================
# 15. GENERATE MODEL COMPARISON SUMMARY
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

    Recall_at_5=(
        "Recall@5",
        "mean"
    ),

    MAP_at_5=(
        "AP@5",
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

if summary.isna().any().any():
    raise ValueError(
        "Model summary contains missing values."
    )

summary.to_csv(
    SUMMARY_OUTPUT_PATH
)


# ============================================================
# 16. FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("MODULE 5 - FOUR MODEL EVALUATION SUMMARY")
print("=" * 70)

print(
    summary.round(4).to_string()
)

print("\nTotal test talks:", len(test_df))

print("Models evaluated:", len(models))

print("Total model-talk evaluations:", len(details))

print("\nGenerated files:")

print(DETAIL_OUTPUT_PATH.name)
print(SUMMARY_OUTPUT_PATH.name)

print("\nIMPORTANT EVALUATION NOTES:")

print(
    "Relevance is estimated using topic-tag overlap."
)

print(
    "Binary relevance: at least one shared topic tag."
)

print(
    "NDCG uses graded Jaccard relevance."
)

print(
    "Recall@5 denominator: all relevant training talks."
)

print(
    "MAP@5 is mean Average Precision at five positions."
)

print(
    "These metrics are not human-labelled relevance scores."
)

print(
    "Collaborative filtering is not evaluated because "
    "user interaction data is unavailable."
)

print("\nMODULE 5 EVALUATION COMPLETED SUCCESSFULLY")
