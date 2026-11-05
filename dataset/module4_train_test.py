import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# 1. Load preprocessed TED dataset
DATASET_PATH = "ted_talks_preprocessed.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully")
print("Total TED Talks:", len(df))

# 2. Validate required column
if "combined_text" not in df.columns:
    raise ValueError("combined_text column is missing")

# 3. Remove empty text records
df = df.dropna(subset=["combined_text"]).copy()
df["combined_text"] = df["combined_text"].astype(str).str.strip()
df = df[df["combined_text"] != ""].reset_index(drop=True)

# 4. Split dataset (80% training, 20% testing)
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

# 5. Display results
print("\nTRAIN / TEST SPLIT")
print("Training talks:", len(train_df))
print("Testing talks:", len(test_df))
print("Total talks:", len(train_df) + len(test_df))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib

# 6. Train TF-IDF using training data only
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

X_train = vectorizer.fit_transform(train_df["combined_text"])
X_test = vectorizer.transform(test_df["combined_text"])

print("\nTF-IDF TRAINING")
print("Training matrix:", X_train.shape)
print("Testing matrix:", X_test.shape)

# 7. Calculate test-to-training similarity
similarity_scores = cosine_similarity(X_test, X_train)

print("Similarity matrix:", similarity_scores.shape)

# 8. Save trained vectorizer
joblib.dump(vectorizer, "module4_tfidf_vectorizer.pkl")

print("TF-IDF vectorizer saved successfully")
# 9. Generate Top-5 recommendations for test talks

recommendation_results = []

for i in range(len(test_df)):

    scores = similarity_scores[i]

    # Get top 5 most similar training talks
    top_indices = scores.argsort()[-5:][::-1]

    test_title = test_df.iloc[i]["title"]

    for rank, train_index in enumerate(top_indices, start=1):

        recommendation_results.append({
            "test_talk": test_title,
            "rank": rank,
            "recommended_talk": train_df.iloc[train_index]["title"],
            "similarity_score": round(float(scores[train_index]), 4)
        })

# 10. Save recommendations
recommendations_df = pd.DataFrame(recommendation_results)

recommendations_df.to_csv(
    "module4_test_recommendations.csv",
    index=False
)

print("\nRECOMMENDATION GENERATION")
print("Test talks:", len(test_df))
print("Recommendations per talk: 5")
print("Total recommendations:", len(recommendations_df))
print("Saved: module4_test_recommendations.csv")

# Display one example
print("\nSAMPLE RECOMMENDATIONS")
print(recommendations_df.head(5).to_string(index=False))

# 11. HYBRID RECOMMENDATION USING RRF

print("\nLoading Module 4 model outputs...")

# Load leakage-free Word2Vec similarity matrix
word2vec_scores = np.load(
    "module4_word2vec_similarity.npy"
)

# Load existing pretrained BERT embeddings
bert_embeddings = np.load("bert_embeddings.npy")
bert_titles = np.load(
    "bert_titles.npy",
    allow_pickle=True
)

# Load Module 4 Word2Vec title alignment files
word2vec_train_titles = np.load(
    "module4_word2vec_train_titles.npy",
    allow_pickle=True
)

word2vec_test_titles = np.load(
    "module4_word2vec_test_titles.npy",
    allow_pickle=True
)

# Validate Word2Vec title alignment
if not np.array_equal(
    word2vec_train_titles,
    train_df["title"].to_numpy()
):
    raise ValueError("Word2Vec training title alignment failed")

if not np.array_equal(
    word2vec_test_titles,
    test_df["title"].to_numpy()
):
    raise ValueError("Word2Vec testing title alignment failed")

# Validate BERT alignment
if bert_embeddings.shape[0] != len(df):
    raise ValueError("BERT embedding row count mismatch")

if not np.array_equal(
    bert_titles,
    df["title"].to_numpy()
):
    raise ValueError("BERT title alignment failed")

# Get original dataset row indices
train_indices = train_df.index.to_numpy()
test_indices = test_df.index.to_numpy()

# Calculate BERT test-to-training similarity
bert_scores = cosine_similarity(
    bert_embeddings[test_indices],
    bert_embeddings[train_indices]
)

# Validate all three similarity matrices
expected_shape = (len(test_df), len(train_df))

for name, scores in [
    ("TF-IDF", similarity_scores),
    ("Word2Vec", word2vec_scores),
    ("BERT", bert_scores)
]:
    if scores.shape != expected_shape:
        raise ValueError(
            f"{name} similarity shape mismatch: {scores.shape}"
        )

print("THREE-MODEL VALIDATION PASSED")
print("TF-IDF:", similarity_scores.shape)
print("Word2Vec:", word2vec_scores.shape)
print("BERT:", bert_scores.shape)

# 12. RECIPROCAL RANK FUSION
print("\nGenerating hybrid recommendations...")

k = 60
hybrid_results = []

for i in range(len(test_df)):

    model_scores = [
        similarity_scores[i],
        word2vec_scores[i],
        bert_scores[i]
    ]

    rrf_scores = np.zeros(len(train_df))

    for scores in model_scores:

        ranked_indices = np.argsort(-scores)

        for rank, train_position in enumerate(
            ranked_indices,
            start=1
        ):
            rrf_scores[train_position] += 1 / (k + rank)

    top_indices = np.argsort(-rrf_scores)[:5]

    for rank, train_position in enumerate(
        top_indices,
        start=1
    ):
        hybrid_results.append({
            "test_talk": test_df.iloc[i]["title"],
            "rank": rank,
            "recommended_talk": train_df.iloc[train_position]["title"],
            "rrf_score": round(
                float(rrf_scores[train_position]),
                6
            )
        })

# 13. SAVE HYBRID RECOMMENDATIONS
hybrid_df = pd.DataFrame(hybrid_results)

hybrid_df.to_csv(
    "module4_hybrid_recommendations.csv",
    index=False
)

print("\nHYBRID RECOMMENDATION ENGINE")
print("Models combined: TF-IDF + Word2Vec + BERT")
print("Fusion method: Reciprocal Rank Fusion")
print("Training talks:", len(train_df))
print("Testing talks:", len(test_df))
print("Recommendations per talk: 5")
print("Total recommendations:", len(hybrid_df))
print("Saved: module4_hybrid_recommendations.csv")

print("\nHYBRID SAMPLE")
print(hybrid_df.head(5).to_string(index=False))

print("\nMODULE 4 HYBRID ENGINE COMPLETED")


# Load existing Module 3 embeddings
word2vec_embeddings = np.load("word2vec_embeddings.npy")
bert_embeddings = np.load("bert_embeddings.npy")

word2vec_titles = np.load("word2vec_titles.npy", allow_pickle=True)
bert_titles = np.load("bert_titles.npy", allow_pickle=True)

# Validate embedding dimensions and title alignment
for name, embeddings, titles in [
    ("Word2Vec", word2vec_embeddings, word2vec_titles),
    ("BERT", bert_embeddings, bert_titles)
]:
    if embeddings.shape[0] != len(df):
        raise ValueError(f"{name} embedding row count mismatch")

    if not np.array_equal(titles, df["title"].to_numpy()):
        raise ValueError(f"{name} title alignment failed")

print("\nTHREE-MODEL VALIDATION PASSED")

# Get original dataset row indices
train_indices = train_df.index.to_numpy()
test_indices = test_df.index.to_numpy()

# Calculate Word2Vec and BERT test-to-training similarities
word2vec_scores = cosine_similarity(
    word2vec_embeddings[test_indices],
    word2vec_embeddings[train_indices]
)

bert_scores = cosine_similarity(
    bert_embeddings[test_indices],
    bert_embeddings[train_indices]
)

# RRF: combine rankings from all three models
k = 60
hybrid_results = []

for i in range(len(test_df)):

    model_scores = [
        similarity_scores[i],
        word2vec_scores[i],
        bert_scores[i]
    ]

    rrf_scores = np.zeros(len(train_df))

    for scores in model_scores:
        ranked_indices = np.argsort(-scores)

        for rank, train_position in enumerate(ranked_indices, start=1):
            rrf_scores[train_position] += 1 / (k + rank)

    top_indices = np.argsort(-rrf_scores)[:5]

    for rank, train_position in enumerate(top_indices, start=1):
        hybrid_results.append({
            "test_talk": test_df.iloc[i]["title"],
            "rank": rank,
            "recommended_talk": train_df.iloc[train_position]["title"],
            "rrf_score": round(float(rrf_scores[train_position]), 6)
        })

# Save hybrid recommendations
hybrid_df = pd.DataFrame(hybrid_results)

hybrid_df.to_csv(
    "module4_hybrid_recommendations.csv",
    index=False
)

print("\nHYBRID RECOMMENDATION ENGINE")
print("Models combined: TF-IDF + Word2Vec + BERT")
print("Fusion method: Reciprocal Rank Fusion")
print("Total recommendations:", len(hybrid_df))
print("Saved: module4_hybrid_recommendations.csv")

print("\nHYBRID SAMPLE")
print(hybrid_df.head(5).to_string(index=False))