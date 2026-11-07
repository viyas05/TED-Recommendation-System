# Module 4 – Four-Model Recommendation Evaluation Report

## 1. Overview

Module 4 evaluates four recommendation approaches for the Personalized TED Talks Recommendation System:

1. TF-IDF
2. Word2Vec
3. BERT
4. Hybrid Recommendation using Reciprocal Rank Fusion (RRF)

The objective is to compare recommendation relevance, ranking quality and diversity using the same held-out test dataset.

## 2. Dataset and Evaluation Setup

| Parameter | Value |
|---|---:|
| Total valid TED Talks | 2,550 |
| Training talks | 2,040 |
| Testing talks | 510 |
| Train-test split | 80:20 |
| Random state | 42 |
| Recommendations per test talk | 5 |
| Models evaluated | 4 |
| Total model-talk evaluations | 2,040 |

The dataset contains 2,550 unique TED Talk titles. No duplicate titles were detected.

All four models were evaluated using the same training and testing split to ensure a consistent comparison.

## 3. Recommendation Models

### 3.1 TF-IDF

TF-IDF (Term Frequency–Inverse Document Frequency) represents TED Talks using weighted word frequencies.

The vectorizer is fitted using training data only. Cosine similarity calculates the similarity between each test talk and the training talks.

### 3.2 Word2Vec

Word2Vec uses the Skip-gram architecture to learn 100-dimensional word embeddings from training talks only.

The training configuration includes:

| Parameter | Value |
|---|---:|
| Architecture | Skip-gram |
| Vector size | 100 |
| Window size | 5 |
| Minimum word count | 2 |
| Negative sampling | 10 |
| Training epochs | 30 |
| Random seed | 42 |
| Workers | 1 |

Talk-level embeddings are generated using TF-IDF-weighted averages of their Word2Vec word vectors.

Sublinear term frequency and inverse document frequency are used to calculate the token weights. Repeated word occurrences are considered during weighting.

The resulting training and testing embeddings are L2-normalized before cosine similarity is calculated.

### 3.3 BERT

BERT uses the pretrained `all-MiniLM-L6-v2` sentence-transformer model to generate 384-dimensional semantic embeddings.

The pretrained embeddings are aligned with the dataset titles and used to calculate test-to-training cosine similarity.

### 3.4 Hybrid RRF

The hybrid model combines rankings from TF-IDF, Word2Vec and BERT using Reciprocal Rank Fusion.

The fusion parameter is k = 60.

The RRF score is calculated as:

\[
RRF(d)=\sum_{m=1}^{3}\frac{1}{60+rank_m(d)}
\]

This approach combines the strengths of different recommendation models without directly combining their differently scaled similarity scores.

## 4. Evaluation Metrics

The following metrics were used:

- **Precision@5:** Fraction of the five recommendations sharing at least one topic tag with the source talk.
- **NDCG@5:** Measures ranking quality using tag Jaccard similarity as graded relevance.
- **Mean Tag Jaccard:** Average topic-tag overlap between source talks and their recommendations.
- **Diversity@5:** Average pairwise tag-based dissimilarity among the five recommended talks.

Topic-tag overlap is used as a relevance proxy because human-labelled relevance judgments are unavailable.

These metrics evaluate different aspects of recommendation quality. Higher relevance does not necessarily mean higher diversity.

## 5. Updated Four-Model Evaluation Results

| Model | Precision@5 | NDCG@5 | Mean Tag Jaccard | Diversity@5 |
|---|---:|---:|---:|---:|
| TF-IDF | 0.8682 | 0.4407 | 0.1717 | 0.8561 |
| Word2Vec | 0.8282 | 0.3789 | 0.1471 | **0.8749** |
| BERT | 0.8894 | 0.4682 | 0.1819 | 0.8531 |
| **Hybrid RRF** | **0.9149** | **0.4923** | **0.1900** | 0.8437 |

### Evaluation summary

- Hybrid RRF achieved the highest Precision@5: **0.9149**.
- Hybrid RRF achieved the highest NDCG@5: **0.4923**.
- Hybrid RRF achieved the highest Mean Tag Jaccard: **0.1900**.
- Word2Vec achieved the highest Diversity@5: **0.8749**.

## 6. Results and Analysis

Hybrid RRF achieved the strongest tag-based relevance and ranking results among the four evaluated approaches.

Its Precision@5 of 0.9149 indicates that approximately 91.49% of recommendation positions had at least one topic tag in common with their corresponding source talks.

BERT achieved the second-best relevance results, followed by TF-IDF and Word2Vec.

Word2Vec achieved the highest Diversity@5 score of 0.8749, indicating greater tag-based dissimilarity among its recommended talks compared with the other approaches.

Hybrid RRF achieved a Diversity@5 score of 0.8437. This demonstrates a relevance-diversity trade-off: the hybrid model provides stronger tag-based relevance while its recommendation lists are somewhat less diverse.

### Word2Vec improvement comparison

The updated Word2Vec pipeline was compared with the previous evaluation.

| Metric | Previous | Updated |
|---|---:|---:|
| Precision@5 | 0.8220 | 0.8282 |
| NDCG@5 | 0.3635 | 0.3789 |
| Mean Tag Jaccard | 0.1425 | 0.1471 |
| Diversity@5 | 0.8745 | 0.8749 |

All four reported metrics improved in the updated experiment.

These results are encouraging, although the improvements should be interpreted within the limitations of the tag-based evaluation method.

## 7. Recommendation Integrity Validation

All four models passed the final recommendation integrity checks.

The following conditions were verified:

- Exactly 510 test talks were evaluated per model.
- Exactly five recommendations were generated for each test talk.
- No duplicate recommendations occurred within a recommendation list.
- No source talk was recommended to itself.
- Every recommended talk belonged to the training dataset.
- Training and testing titles did not overlap.
- No missing recommendation values were found.
- All recommendation ranks were valid.
- All four recommendation models completed successfully.

Duplicate-title validation also confirmed that all 2,550 dataset titles were unique.

## 8. Generated Evaluation Files

The evaluation process generated:

1. `module4_four_model_evaluation_details.csv` – Detailed evaluation metrics for each model and test talk.
2. `module4_four_model_evaluation_summary.csv` – Average metric comparison across all four models.

The evaluation script is:

`dataset/module4_four_model_evaluation.py`

The recommendation engine and Word2Vec training scripts are:

- `dataset/module4_train_test.py`
- `dataset/module4_word2vec.py`

## 9. Limitations

- Topic-tag overlap is a proxy for recommendation relevance, not human-labelled ground truth.
- Talks with related meanings may have different topic tags.
- Sharing a topic tag does not necessarily mean two talks are genuinely relevant.
- The evaluation does not include real user interactions or user feedback.
- The reported results should not be interpreted as measured user satisfaction or production recommendation accuracy.
- The observed Word2Vec improvements are based on the current experimental setup and do not establish generalization to other datasets.

## 10. Conclusion

Four recommendation approaches were evaluated using the same 510 held-out TED Talks.

Hybrid RRF achieved the strongest tag-based relevance and ranking results, with:

- Precision@5: **0.9149**
- NDCG@5: **0.4923**
- Mean Tag Jaccard: **0.1900**

Word2Vec achieved the highest Diversity@5 score of **0.8749**.

All four approaches passed recommendation integrity validation.

Therefore, Hybrid RRF is selected as the leading recommendation approach for the next stage of the project, while Word2Vec provides the strongest diversity result in this evaluation.

Further evaluation using human relevance judgments and real user feedback would help establish actual recommendation quality and user satisfaction.
