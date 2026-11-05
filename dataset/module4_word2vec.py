
import pandas as pd
import numpy as np

from pathlib import Path
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import text
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
import joblib

# 1. Project paths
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

# 2. Load dataset
print("\nLoading TED Talks dataset...")

df = pd.read_csv(DATASET_PATH)

if not {"title", "combined_text"}.issubset(df.columns):
    raise ValueError("Required columns are missing.")

df = df.dropna(subset=["combined_text"]).copy()
df["combined_text"] = df["combined_text"].astype(str).str.strip()
df = df[df["combined_text"] != ""].reset_index(drop=True)

print("Total TED Talks:", len(df))

# 3. Train/test split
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

# 4. Text preprocessing
stop_words = set(text.ENGLISH_STOP_WORDS)

def preprocess_text(content):
    tokens = simple_preprocess(
        str(content),
        deacc=True,
        min_len=2,
        max_len=30
    )
    return [word for word in tokens if word not in stop_words]

train_tokens = [
    preprocess_text(value)
    for value in train_df["combined_text"]
]

test_tokens = [
    preprocess_text(value)
    for value in test_df["combined_text"]
]

if not any(train_tokens):
    raise ValueError("Training data contains no valid tokens.")

# 5. Train Word2Vec using training data only
print("\nTraining Word2Vec on training talks...")

word2vec_model = Word2Vec(
    sentences=train_tokens,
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

print("Vocabulary size:", len(word2vec_model.wv))
print("Vector dimensions:", word2vec_model.vector_size)

# 6. Fit TF-IDF on training data only
train_texts = [" ".join(tokens) for tokens in train_tokens]
test_texts = [" ".join(tokens) for tokens in test_tokens]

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

# 7. Generate TF-IDF weighted Word2Vec embeddings
def generate_embeddings(tokens_list, tfidf_matrix, model, vectorizer):
    vocabulary = vectorizer.vocabulary_
    idf_values = vectorizer.idf_

    embeddings = np.zeros(
        (len(tokens_list), model.vector_size),
        dtype=np.float32
    )

    for i, tokens in enumerate(tokens_list):
        vectors = []
        weights = []

        for word in set(tokens):
            if word in vocabulary and word in model.wv:
                word_index = vocabulary[word]
                vectors.append(model.wv[word])
                weights.append(idf_values[word_index])

        if vectors:
            embeddings[i] = np.average(
                np.asarray(vectors),
                axis=0,
                weights=np.asarray(weights)
            )

    return embeddings

train_embeddings = generate_embeddings(
    train_tokens, train_tfidf, word2vec_model, vectorizer
)

test_embeddings = generate_embeddings(
    test_tokens, test_tfidf, word2vec_model, vectorizer
)

# 8. Validate embeddings
if not np.isfinite(train_embeddings).all():
    raise ValueError("Invalid training embeddings.")

if not np.isfinite(test_embeddings).all():
    raise ValueError("Invalid testing embeddings.")

train_norms = np.linalg.norm(train_embeddings, axis=1)
test_norms = np.linalg.norm(test_embeddings, axis=1)

if np.any(train_norms == 0) or np.any(test_norms == 0):
    raise ValueError("Zero embeddings found. Inspect text coverage.")

# 9. Normalize embeddings
train_embeddings = normalize(train_embeddings, norm="l2")
test_embeddings = normalize(test_embeddings, norm="l2")

# 10. Calculate test-to-training similarity
similarity_matrix = cosine_similarity(
    test_embeddings,
    train_embeddings
)

print("\nWORD2VEC SIMILARITY")
print("Similarity matrix:", similarity_matrix.shape)

# 11. Save trained models and embeddings
word2vec_model.save(str(MODEL_PATH))
joblib.dump(vectorizer, VECTORIZER_PATH)

np.save(TRAIN_EMBEDDINGS_PATH, train_embeddings)
np.save(TEST_EMBEDDINGS_PATH, test_embeddings)

np.save(TRAIN_TITLES_PATH, train_df["title"].to_numpy())
np.save(TEST_TITLES_PATH, test_df["title"].to_numpy())

np.save(SIMILARITY_PATH, similarity_matrix)

print("\nMODULE 4 WORD2VEC OUTPUTS SAVED")

print("Model:", MODEL_PATH.name)
print("Vectorizer:", VECTORIZER_PATH.name)
print("Training embeddings:", train_embeddings.shape)
print("Testing embeddings:", test_embeddings.shape)
print("Similarity matrix:", similarity_matrix.shape)

print("\nMODULE 4 WORD2VEC COMPLETED SUCCESSFULLY")
