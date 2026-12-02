
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "dataset" / "ted_talks_merged.csv"

RECOMMENDATION_PATH = (
    ROOT / "integration_staging" / "v2" /
    "recommendations" / "hybrid_rrf_v2.csv"
)

BERT_EMBEDDINGS_PATH = (
    ROOT / "integration_staging" / "v2" /
    "models" / "production_bert_embeddings.npy"
)

BERT_TITLES_PATH = (
    ROOT / "integration_staging" / "v2" /
    "models" / "production_bert_titles.npy"
)


def normalize_title(value):
    return " ".join(
        str(value).replace("\xa0", " ").split()
    ).casefold()


@lru_cache(maxsize=1)
def load_semantic_model():
    """Load the existing MiniLM model once."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def load_ted_knowledge():
    """Load TED data, verified BERT embeddings and Hybrid RRF results."""

    for path in [
        DATA_PATH,
        RECOMMENDATION_PATH,
        BERT_EMBEDDINGS_PATH,
        BERT_TITLES_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    talks = pd.read_csv(DATA_PATH).fillna("")
    recommendations = pd.read_csv(RECOMMENDATION_PATH).fillna("")

    embeddings = np.load(
        BERT_EMBEDDINGS_PATH,
        allow_pickle=False
    )

    bert_titles = np.load(
        BERT_TITLES_PATH,
        allow_pickle=True
    )

    normalized_titles = [
        normalize_title(title) for title in bert_titles
    ]

    dataset_titles = [
        normalize_title(title) for title in talks["title"]
    ]

    if embeddings.shape != (len(bert_titles), 384):
        raise ValueError("Invalid BERT embedding dimensions.")

    if not np.isfinite(embeddings).all():
        raise ValueError("BERT embeddings contain invalid values.")

    if normalized_titles != dataset_titles:
        raise ValueError(
            "BERT titles do not match the TED dataset order."
        )

    if len(set(normalized_titles)) != len(normalized_titles):
        raise ValueError("Duplicate normalized BERT titles found.")

    talks["_normalized_title"] = dataset_titles

    talk_lookup = {
        row["_normalized_title"]: row
        for _, row in talks.iterrows()
    }

    recommendations["_normalized_seed"] = (
        recommendations["test_talk"].apply(normalize_title)
    )

    return talks, recommendations, embeddings, talk_lookup


def get_talk_details(title):
    """Return verified information from the TED dataset."""

    _, _, _, lookup = load_ted_knowledge()

    row = lookup.get(normalize_title(title))

    if row is None:
        return None

    transcript = str(row.get("transcript", ""))

    return {
        "title": str(row.get("title", "")),
        "speaker": str(row.get("main_speaker", "")),
        "description": str(row.get("description", "")),
        "tags": str(row.get("tags", "")),
        "transcript": transcript,
        "url": str(row.get("url", "")),
        "views": str(row.get("views", "")),
        "transcript_available": bool(transcript.strip())
    }


def retrieve_ted_talks(query, limit=5, model=None):
    """
    Use BERT semantic similarity to find a matching talk.
    Retrieve its actual recommendations from Hybrid RRF.
    """

    if not query or not query.strip():
        return {"matched_talk": None, "recommendations": []}

    talks, recs, embeddings, lookup = load_ted_knowledge()

    if model is None:
        model = load_semantic_model()

    query_embedding = model.encode(
        query.strip(),
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    ).reshape(1, -1)

    if query_embedding.shape[1] != embeddings.shape[1]:
        raise ValueError("Query and stored BERT dimensions do not match.")

    scores = cosine_similarity(
        query_embedding,
        embeddings
    ).flatten()

    best_index = int(np.argmax(scores))
    seed_title = str(talks.iloc[best_index]["title"])

    seed = get_talk_details(seed_title)

    seed["query_similarity"] = round(
        float(scores[best_index]), 4
    )

    seed_key = normalize_title(seed_title)

    matched = recs[
        recs["_normalized_seed"] == seed_key
    ].copy()

    matched = matched.sort_values("rank").head(
        max(1, int(limit))
    )

    results = []

    for _, rec in matched.iterrows():
        details = lookup.get(
            normalize_title(rec["recommended_talk"])
        )

        if details is None:
            continue

        results.append({
            "title": str(details["title"]),
            "speaker": str(details.get("main_speaker", "")),
            "description": str(details.get("description", "")),
            "tags": str(details.get("tags", "")),
            "transcript_available": bool(
                str(details.get("transcript", "")).strip()
            ),
            "url": str(details.get("url", "")),
            "rank": int(rec["rank"]),
            "rrf_score": float(rec["rrf_score"])
        })

    return {
        "matched_talk": seed,
        "recommendations": results
    }


def build_ted_context(query, limit=5, model=None):
    """Build factual TED context for Gemini."""

    result = retrieve_ted_talks(
        query,
        limit=limit,
        model=model
    )

    seed = result["matched_talk"]

    if not seed:
        return "No TED Talk query was provided."

    parts = [
        "Information verified from the project's TED dataset.",
        f"Closest matching talk: {seed['title']}",
        f"Speaker: {seed['speaker']}",
        f"Description: {seed['description']}",
        f"Tags: {seed['tags']}",
        f"TED URL: {seed['url']}",
        f"Query similarity: {seed['query_similarity']}",
        "Existing Hybrid RRF recommendations:"
    ]

    for talk in result["recommendations"]:
        parts.append(
            f"Rank {talk['rank']}: {talk['title']} "
            f"by {talk['speaker']}. "
            f"Description: {talk['description']} "
            f"RRF score: {talk['rrf_score']:.6f}. "
            f"URL: {talk['url']}"
        )

    return "\n".join(parts)
