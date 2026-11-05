@'
# Module 4 â€“ Develop Recommendation Engine

## 1. Project Overview

Module 4 develops a TED Talks recommendation engine using machine learning.

The system uses three text representation models:
1. TF-IDF
2. Word2Vec
3. BERT

Their rankings are combined using Reciprocal Rank Fusion (RRF).

## 2. Dataset and Train-Test Split

- Total TED Talks: 2,550
- Training talks: 2,040
- Testing talks: 510
- Split ratio: 80:20
- Random state: 42

The same split is used across the Module 4 training workflows.

## 3. TF-IDF Recommendation Model

TF-IDF converts text into numerical feature vectors. It gives greater importance to terms that are frequent in a talk but less common across the dataset.

Configuration:
- Method: TfidfVectorizer
- Stop words: English
- Maximum features: 10,000
- Fitted using training data only

Output:
- Training matrix: (2040, 10000)
- Testing matrix: (510, 10000)
- Test-to-training similarity matrix: (510, 2040)

Similarity is calculated using cosine similarity.

Saved model:
- module4_tfidf_vectorizer.pkl

## 4. Word2Vec Recommendation Model

Word2Vec learns word representations from surrounding word contexts. The Skip-gram method predicts surrounding context words from a target word.

Configuration:
- Algorithm: Skip-gram
- Vector size: 100
- Window size: 5
- Minimum word count: 2
- Negative sampling: 10
- Subsampling: 0.0001
- Epochs: 30
- Random seed: 42

TF-IDF weights are used to calculate weighted-average talk embeddings.

Both Word2Vec training and TF-IDF weighting are fitted on training talks only.

Output:
- Training embeddings: (2040, 100)
- Testing embeddings: (510, 100)
- Similarity matrix: (510, 2040)

Saved files:
- module4_word2vec.model
- module4_word2vec_tfidf.pkl
- module4_word2vec_train.npy
- module4_word2vec_test.npy
- module4_word2vec_similarity.npy
- module4_word2vec_train_titles.npy
- module4_word2vec_test_titles.npy

## 5. BERT Recommendation Model

BERT-based sentence embeddings represent the contextual meaning of text.

Configuration:
- Model: all-MiniLM-L6-v2
- Framework: Sentence Transformers
- Embedding dimensions: 384
- Model type: Pretrained frozen encoder

The pretrained encoder was not fine-tuned on the TED dataset. Its embeddings were generated independently using the pretrained model.

The embeddings are aligned with the common dataset split for similarity calculations.

Output:
- Complete embeddings: (2550, 384)
- Test-to-training similarity matrix: (510, 2040)

Saved files:
- bert_embeddings.npy
- bert_titles.npy

## 6. Hybrid Recommendation Engine

Each model captures different information:

- TF-IDF captures important shared terms.
- Word2Vec captures word-level semantic relationships.
- BERT captures contextual meaning.

The three model rankings are combined using Reciprocal Rank Fusion.

### Reciprocal Rank Fusion

RRF combines ranked results instead of directly averaging similarity scores.

Formula:

RRF(d) = Sum of 1 / (k + rank(d))

Where:
- d represents a candidate TED Talk.
- k is the ranking constant.
- rank(d) is the candidate position in a model ranking.
- k = 60 in this project.

The system combines the rankings from TF-IDF, Word2Vec and BERT, then selects the five candidates with the highest RRF scores.

Output:
- Test talks: 510
- Recommendations per talk: 5
- Total recommendation rows: 2,550

Saved file:
- module4_hybrid_recommendations.csv

## 7. Training Workflow

1. Load the preprocessed TED Talks dataset.
2. Clean empty text records.
3. Split the dataset into training and testing sets.
4. Fit TF-IDF using training text.
5. Train Word2Vec using training text.
6. Generate TF-IDF-weighted Word2Vec embeddings.
7. Generate BERT embeddings using the pretrained encoder.
8. Calculate test-to-training similarity scores.
9. Combine model rankings using RRF.
10. Generate five recommendations per test talk.
11. Save trained models, vectorizers, embeddings and recommendation outputs.

## 8. Validation Results

The following implementation checks passed:

| Validation | Result |
|---|---|
| Total dataset | 2,550 |
| Training talks | 2,040 |
| Testing talks | 510 |
| TF-IDF dimensions | Passed |
| Word2Vec dimensions | Passed |
| BERT dimensions | Passed |
| Hybrid recommendation rows | 2,550 |
| Five recommendations per talk | Passed |
| Ranking sequence 1â€“5 | Passed |
| Self-recommendations | 0 |
| Duplicate pairs | 0 |
| Missing values | 0 |
| Positive RRF scores | Passed |

These checks validate the implementation and output structure. They do not independently establish recommendation relevance or ranking quality.

## 9. Collaborative Filtering Limitation

Traditional collaborative filtering requires genuine user-item interaction information, such as ratings, likes, clicks or watch history.

The available TED Talks dataset contains talk information but does not provide genuine user interaction records.

Therefore, a traditional collaborative filtering model and a genuine user-item interaction matrix could not be trained.

This project instead implements a multi-model content-based hybrid recommendation engine using TF-IDF, Word2Vec and BERT.

No artificial user ratings or interaction records were created.

## 10. Module 4 Conclusion

Module 4 successfully developed a multi-model TED Talks recommendation engine using TF-IDF, Word2Vec and BERT.

Reciprocal Rank Fusion combines their rankings to generate five recommendations for each test talk.

The next stage is Module 5: Recommendation Evaluation Metrics.

Planned evaluation metrics:
- Precision@K
- Recall@K
- NDCG@K
- Mean Average Precision (MAP)

Final model comparison and selection will be based on evaluation results.
