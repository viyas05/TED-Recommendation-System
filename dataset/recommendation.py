
import pandas as pd
import numpy as np
import joblib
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
BERT_PATH = PROJECT_DIR / "bert_embeddings.npy"

WORD2VEC_TITLES_PATH = PROJECT_DIR / "word2vec_titles.npy"
BERT_TITLES_PATH = PROJECT_DIR / "bert_titles.npy"

MODEL_PATH = PROJECT_DIR / "tfidf_vectorizer.pkl"

CHART_PATH = PROJECT_DIR / "three_model_comparison.png"
FEATURE_CHART_PATH = PROJECT_DIR / "feature_importance.png"


# ==========================================
# 2. LOAD DATASET
# ==========================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

df = pd.read_csv(DATASET_PATH)

required_columns = ["title", "combined_text"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

df["title"] = df["title"].fillna("").astype(str)
df["combined_text"] = df["combined_text"].fillna("").astype(str)

df = df[df["combined_text"].str.strip() != ""].reset_index(drop=True)

if df.empty:
    raise ValueError("No valid TED Talks found.")


# ==========================================
# 3. CREATE TF-IDF EMBEDDINGS
# ==========================================

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

tfidf_matrix = tfidf.fit_transform(df["combined_text"])

joblib.dump(tfidf, MODEL_PATH)


# ==========================================
# 4. LOAD WORD2VEC EMBEDDINGS
# ==========================================

if not WORD2VEC_PATH.exists():
    raise FileNotFoundError(
        f"Word2Vec embeddings not found: {WORD2VEC_PATH}"
    )

word2vec_matrix = np.load(WORD2VEC_PATH)


# ==========================================
# 5. LOAD BERT EMBEDDINGS
# ==========================================

if not BERT_PATH.exists():
    raise FileNotFoundError(
        f"BERT embeddings not found: {BERT_PATH}"
    )

bert_matrix = np.load(BERT_PATH)


# ==========================================
# 6. VALIDATE EMBEDDING MATRICES
# ==========================================

number_of_talks = len(df)

for name, matrix in [
    ("Word2Vec", word2vec_matrix),
    ("BERT", bert_matrix)
]:

    if matrix.ndim != 2:
        raise ValueError(
            f"{name} embeddings must be a 2D matrix."
        )

    if matrix.shape[0] != number_of_talks:
        raise ValueError(
            f"{name} row count mismatch. "
            f"Dataset: {number_of_talks}, "
            f"Embeddings: {matrix.shape[0]}. "
            "Check that embeddings were generated from the same "
            "dataset in the same row order."
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            f"{name} embeddings contain invalid values."
        )


# ==========================================
# 6A. VALIDATE TED TALK TITLE ALIGNMENT
# ==========================================

dataset_titles = df["title"].to_numpy(dtype=str)

title_files = {
    "Word2Vec": WORD2VEC_TITLES_PATH,
    "BERT": BERT_TITLES_PATH
}

for model_name, title_path in title_files.items():

    if not title_path.exists():
        raise FileNotFoundError(
            f"{model_name} title mapping not found: {title_path}"
        )

    embedding_titles = np.load(
        title_path,
        allow_pickle=False
    )

    if embedding_titles.ndim != 1:
        raise ValueError(
            f"{model_name} title mapping must be one-dimensional."
        )

    embedding_titles = embedding_titles.astype(str)

    if len(embedding_titles) != number_of_talks:
        raise ValueError(
            f"{model_name} title mapping count mismatch."
        )

    if not np.array_equal(dataset_titles, embedding_titles):
        raise ValueError(
            f"{model_name} title order does not match the dataset."
        )

    print(
        f"{model_name} title alignment verified successfully."
    )


# ==========================================
# 7. CALCULATE SIMILARITY MATRICES
# ==========================================

tfidf_similarity = cosine_similarity(tfidf_matrix)

word2vec_similarity = cosine_similarity(word2vec_matrix)

bert_similarity = cosine_similarity(bert_matrix)


print("\n======================================")
print("THREE MODEL COMPARISON READY")
print("======================================")

print("Number of TED Talks:", number_of_talks)

print("TF-IDF matrix shape:", tfidf_matrix.shape)
print("Word2Vec matrix shape:", word2vec_matrix.shape)
print("BERT matrix shape:", bert_matrix.shape)

print("\nSimilarity matrices created successfully!")


# ==========================================
# 8. RECOMMENDATION FUNCTION
# ==========================================

def get_recommendations(similarity_matrix, talk_index, top_n=5):

    scores = list(
        enumerate(similarity_matrix[talk_index])
    )

    scores.sort(
        key=lambda item: item[1],
        reverse=True
    )

    scores = [
        (index, score)
        for index, score in scores
        if index != talk_index
    ]

    return scores[:top_n]


# ==========================================
# 9. DISPLAY AND COMPARE ALL THREE MODELS
# ==========================================

def recommend_talks(talk_title, top_n=5):

    matches = df[
        df["title"].str.casefold() == talk_title.casefold()
    ]

    if matches.empty:
        print("\nTED Talk not found:", talk_title)
        print("Please enter an exact title.")
        return

    talk_index = matches.index[0]

    models = {
        "TF-IDF": tfidf_similarity,
        "Word2Vec": word2vec_similarity,
        "BERT": bert_similarity
    }

    comparison_titles = []
    comparison_scores = []
    comparison_labels = []

    print("\n======================================")
    print("THREE MODEL RECOMMENDATION COMPARISON")
    print("======================================")

    print(
        "Selected TED Talk:",
        df.iloc[talk_index]["title"]
    )

    for model_name, similarity_matrix in models.items():

        results = get_recommendations(
            similarity_matrix,
            talk_index,
            top_n
        )

        print(
            f"\n========== {model_name} RECOMMENDATIONS =========="
        )

        for index, score in results:

            title = df.iloc[index]["title"]
            percentage = score * 100

            print(f"Title: {title}")
            print(f"Cosine Similarity: {percentage:.2f}%")
            print("-" * 50)

            comparison_titles.append(title)
            comparison_scores.append(percentage)
            comparison_labels.append(model_name)


    # ======================================
    # 10. CREATE MODEL COMPARISON CHART
    # ======================================

    plt.figure(figsize=(14, 10))

    y_positions = np.arange(len(comparison_titles))

    bars = plt.barh(
        y_positions,
        comparison_scores
    )

    labels = [
        f"{model}: {title}"
        for model, title in zip(
            comparison_labels,
            comparison_titles
        )
    ]

    plt.yticks(y_positions, labels)

    plt.xlabel("Cosine Similarity (%)")
    plt.ylabel("Recommendation Model and TED Talk")

    plt.title(
        "TF-IDF vs Word2Vec vs BERT Recommendations"
    )

    plt.xlim(0, 105)

    for bar, score in zip(bars, comparison_scores):

        plt.text(
            score + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.2f}%",
            va="center"
        )

    plt.tight_layout()

    plt.savefig(
        CHART_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nComparison chart saved to:", CHART_PATH)

    plt.show()
    plt.close()


    # ======================================
    # 11. TF-IDF FEATURE IMPORTANCE
    # ======================================

    feature_names = tfidf.get_feature_names_out()

    talk_vector = (
        tfidf_matrix[talk_index].toarray().flatten()
    )

    top_indices = talk_vector.argsort()[-10:][::-1]

    top_words = feature_names[top_indices]
    top_scores = talk_vector[top_indices]

    print("\n========== TOP 10 IMPORTANT WORDS ==========")

    for word, score in zip(top_words, top_scores):

        print(f"{word}: {score:.4f}")

    plt.figure(figsize=(10, 6))

    plt.barh(
        top_words[::-1],
        top_scores[::-1]
    )

    plt.xlabel("TF-IDF Score")
    plt.ylabel("Important Words")

    plt.title(
        "Top 10 Important Words in TED Talk"
    )

    plt.tight_layout()

    plt.savefig(
        FEATURE_CHART_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    print(
        "\nFeature importance chart saved to:",
        FEATURE_CHART_PATH
    )

    plt.show()
    plt.close()


# ==========================================
# 12. INTERACTIVE RECOMMENDATION SYSTEM
# ==========================================

def main():

    print("\n======================================")
    print("TED TALKS THREE MODEL COMPARISON")
    print("======================================")

    print("Models: TF-IDF, Word2Vec and BERT")

    print("Enter an exact TED Talk title.")
    print("Type 'exit' to close the program.")

    while True:

        user_title = input(
            "\nEnter TED Talk title: "
        ).strip()

        if user_title.casefold() == "exit":

            print("Thank you for using the system!")
            break

        if not user_title:

            print("Please enter a TED Talk title.")
            continue

        recommend_talks(user_title)


if __name__ == "__main__":

    main()
