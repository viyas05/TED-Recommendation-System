
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. PROJECT PATHS
# ==========================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

DATASET_PATH = PROJECT_DIR / "ted_talks_preprocessed.csv"
WORD2VEC_PATH = PROJECT_DIR / "word2vec_embeddings.npy"
WORD2VEC_TITLES_PATH = PROJECT_DIR / "word2vec_titles.npy"
BERT_PATH = PROJECT_DIR / "bert_embeddings.npy"

GRAPH_PATH = PROJECT_DIR / "three_model_comparison.png"


# ==========================================
# 2. CHECK REQUIRED FILES
# ==========================================

required_files = [
    DATASET_PATH,
    WORD2VEC_PATH,
    WORD2VEC_TITLES_PATH,
    BERT_PATH
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )


# ==========================================
# 3. LOAD TED TALKS DATASET
# ==========================================

print("\nLoading TED Talks dataset...")

df = pd.read_csv(DATASET_PATH)

df["title"] = df["title"].fillna("").astype(str)
df["combined_text"] = (
    df["combined_text"].fillna("").astype(str)
)

titles = df["title"].to_numpy(dtype=str)
texts = df["combined_text"].to_numpy(dtype=str)

number_of_talks = len(df)

print("Dataset loaded successfully!")
print("Number of TED Talks:", number_of_talks)


# ==========================================
# 4. CREATE TF-IDF EMBEDDINGS
# ==========================================

print("\nCreating TF-IDF embeddings...")

tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

tfidf_matrix = tfidf_vectorizer.fit_transform(texts)

print("TF-IDF matrix shape:", tfidf_matrix.shape)


# ==========================================
# 5. LOAD WORD2VEC EMBEDDINGS
# ==========================================

print("\nLoading Word2Vec embeddings...")

word2vec_embeddings = np.load(WORD2VEC_PATH)
word2vec_titles = np.load(
    WORD2VEC_TITLES_PATH,
    allow_pickle=False
)

print("Word2Vec matrix shape:", word2vec_embeddings.shape)

if not np.array_equal(titles, word2vec_titles):
    raise ValueError(
        "Word2Vec title order does not match dataset!"
    )

print("Word2Vec title alignment verified!")


# ==========================================
# 6. LOAD BERT EMBEDDINGS
# ==========================================

print("\nLoading BERT embeddings...")

bert_embeddings = np.load(BERT_PATH)

print("BERT matrix shape:", bert_embeddings.shape)


# ==========================================
# 7. VALIDATE ALL THREE MODELS
# ==========================================

print("\nValidating models...")

models = {
    "TF-IDF": tfidf_matrix,
    "Word2Vec": word2vec_embeddings,
    "BERT": bert_embeddings
}

for model_name, matrix in models.items():

    if matrix.shape[0] != number_of_talks:
        raise ValueError(
            f"{model_name} row count does not match dataset!"
        )

    # TF-IDF is a sparse matrix.
    # Its stored values are in matrix.data.
    if model_name == "TF-IDF":
        valid_values = np.isfinite(matrix.data).all()

    else:
        matrix = np.asarray(
            matrix,
            dtype=np.float32
        )

        valid_values = np.isfinite(matrix).all()

    if not valid_values:
        raise ValueError(
            f"{model_name} contains invalid values!"
        )

    print(model_name, "validation successful!")

# Additional dimension checks

if word2vec_embeddings.ndim != 2:
    raise ValueError("Word2Vec embeddings must be 2D!")

if bert_embeddings.ndim != 2:
    raise ValueError("BERT embeddings must be 2D!")

print("\nAll three models passed validation!")


# ==========================================
# 8. CALCULATE COSINE SIMILARITY
# ==========================================

print("\nCalculating cosine similarity...")

similarities = {

    "TF-IDF": cosine_similarity(tfidf_matrix),

    "Word2Vec": cosine_similarity(
        word2vec_embeddings
    ),

    "BERT": cosine_similarity(
        bert_embeddings
    )

}

for model_name, matrix in similarities.items():

    print(
        model_name,
        "similarity matrix shape:",
        matrix.shape
    )


# ==========================================
# 9. GET USER INPUT
# ==========================================

print("\n======================================")
print("THREE MODEL TED TALK COMPARISON")
print("======================================")

print("\nEnter an exact TED Talk title.")

selected_title = input(
    "\nEnter TED Talk title: "
).strip()

matching_indices = np.where(
    titles == selected_title
)[0]

if len(matching_indices) == 0:

    print("\nTitle not found!")

    print("Please enter an exact title from the dataset.")

    raise SystemExit

selected_index = matching_indices[0]

print("\nSelected TED Talk:", titles[selected_index])


# ==========================================
# 10. GENERATE TOP 5 RECOMMENDATIONS
# ==========================================

recommendations = {}

for model_name, similarity_matrix in similarities.items():

    scores = similarity_matrix[selected_index].copy()

    # Exclude the selected talk itself
    scores[selected_index] = -np.inf

    top_indices = np.argsort(scores)[::-1][:5]

    recommendations[model_name] = []

    print("\n======================================")
    print(model_name, "RECOMMENDATIONS")
    print("======================================")

    for index in top_indices:

        recommended_title = titles[index]

        score = scores[index] * 100

        recommendations[model_name].append(
            (recommended_title, score)
        )

        print("\nTitle:", recommended_title)

        print(
            f"Cosine similarity: {score:.2f}%"
        )

        print("--------------------------------------")


# ==========================================
# 11. CREATE THREE MODEL COMPARISON GRAPH
# ==========================================

print("\nCreating three-model comparison graph...")

fig, axes = plt.subplots(
    1,
    3,
    figsize=(22, 9)
)

fig.suptitle(
    "TF-IDF vs Word2Vec vs BERT",
    fontsize=18
)

for ax, (model_name, results) in zip(
    axes,
    recommendations.items()
):

    result_titles = [
        item[0] for item in results
    ]

    result_scores = [
        item[1] for item in results
    ]

    ax.barh(
        result_titles,
        result_scores
    )

    ax.set_title(
        model_name + " Recommendations"
    )

    ax.set_xlabel(
        "Cosine Similarity (%)"
    )

    ax.invert_yaxis()

    for i, score in enumerate(result_scores):

        ax.text(
            score,
            i,
            f" {score:.2f}%",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    GRAPH_PATH,
    dpi=300,
    bbox_inches="tight"
)

print("\n======================================")
print("THREE MODEL COMPARISON COMPLETED!")
print("======================================")

print("Graph saved successfully:")
print(GRAPH_PATH)

plt.show()
