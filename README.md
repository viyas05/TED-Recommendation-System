# Personalized TED Talks Recommendation System Using Machine Learning

**Infosys Springboard Virtual Internship 7.0 – AI 4**

## 1. Project Overview

The Personalized TED Talks Recommendation System recommends TED Talks based on their content, including titles, descriptions, tags and transcripts.

The project explores Natural Language Processing (NLP), text vectorization, semantic embeddings and similarity-based recommendation techniques to identify talks with related topics.

## 2. Objectives

- Prepare and preprocess TED Talks metadata and transcripts.
- Convert text into numerical feature representations.
- Develop content-based recommendation models.
- Compare multiple recommendation approaches.
- Evaluate recommendation relevance and diversity.
- Combine complementary models using a hybrid ranking approach.

## 3. Technologies Used

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Natural Language Processing:** TF-IDF, Word2Vec, BERT
- **Similarity Measurement:** Cosine Similarity
- **Recommendation Strategy:** Content-Based Filtering, Reciprocal Rank Fusion (RRF)
- **Development Environment:** Visual Studio Code
- **Version Control:** Git and GitHub

## 4. Recommendation Models

The project evaluates four recommendation approaches:

1. **TF-IDF:** Represents talks using term frequency and inverse document frequency.
2. **Word2Vec:** Learns word embeddings and generates weighted document representations.
3. **BERT:** Uses pretrained sentence embeddings to capture contextual semantic information.
4. **Hybrid RRF:** Combines the rankings from TF-IDF, Word2Vec and BERT using Reciprocal Rank Fusion.

## 5. Module Overview

| Module | Work completed |
|---|---|
| Module 1 | Dataset understanding and exploration |
| Module 2 | Data cleaning, merging and preprocessing |
| Module 3 | Feature engineering and vectorization |
| Module 4 | Recommendation engine development and four-model evaluation |

## 6. Module 4 Evaluation

The Module 4 experiments use an 80:20 training/testing split:

- Training talks: 2,040
- Testing talks: 510
- Random state: 42
- Recommendation count: Top 5 per test talk

The evaluation compares recommendation relevance and diversity using:

- Precision@5
- NDCG@5
- Mean Tag Jaccard Similarity
- Diversity@5

### Evaluation Results

| Model | Precision@5 | NDCG@5 | Mean Tag Jaccard | Diversity@5 |
|---|---:|---:|---:|---:|
| TF-IDF | 0.8682 | 0.4407 | 0.1717 | 0.8561 |
| Word2Vec | 0.8282 | 0.3789 | 0.1471 | **0.8749** |
| BERT | 0.8894 | 0.4682 | 0.1819 | 0.8531 |
| **Hybrid RRF** | **0.9149** | **0.4923** | **0.1900** | 0.8437 |

**Key observations:**

- Hybrid RRF achieved the highest Precision@5, NDCG@5 and Mean Tag Jaccard.
- Word2Vec achieved the highest Diversity@5.
- Hybrid RRF provided the strongest tag-based relevance and ranking results in this evaluation.

**Evaluation note:** These metrics use TED Talk topic tags as a relevance proxy. They do not represent human-labelled relevance or actual user satisfaction.

For detailed methodology and validation results, see `dataset/MODULE4_MODEL_EVALUATION_REPORT.md`.

## 7. Project Structure

```text
TED_Recommendation/
│
├── dataset/
│   ├── recommendation.py
│   ├── bert_recommendation.py
│   ├── module4_train_test.py
│   ├── module4_word2vec.py
│   ├── module4_four_model_evaluation.py
│   ├── MODULE4_MODEL_EVALUATION_REPORT.md
│   └── dataset/
│       └── word2vec_recommendation.py
│
├── archive/
│   └── exploratory_scripts/
│
├── module4_test_recommendations.csv
├── module4_hybrid_recommendations.csv
├── module4_word2vec.model
├── module4_word2vec_similarity.npy
├── module4_word2vec_train.npy
├── module4_word2vec_test.npy
├── module4_word2vec_tfidf.pkl
├── module4_tfidf_vectorizer.pkl
│
├── ted_talks_preprocessed.csv
├── README.md
└── .gitignore
```

*This is a high-level structure; additional generated artifacts and documentation may also be present.*

## 8. Running the Module 4 Pipeline

Create and activate a Python virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
pip install pandas numpy scikit-learn gensim joblib
```

Run the Module 4 Word2Vec training:

```powershell
python dataset\module4_word2vec.py
```

Run the recommendation engine:

```powershell
python dataset\module4_train_test.py
```

Run the four-model evaluation:

```powershell
python dataset\module4_four_model_evaluation.py
```

The preprocessed TED Talks dataset and the required pretrained BERT embeddings must be available at the paths expected by the scripts.

## 9. Limitations

- The current recommendation approach is content-based.
- Real user interaction data is not available for collaborative filtering.
- Topic-tag overlap is used as an evaluation proxy.
- Recommendation quality should also be assessed through human feedback and real user interactions in future work.

## 10. Future Enhancements

- Develop an interactive recommendation interface.
- Collect user preferences and feedback.
- Explore collaborative filtering when sufficient interaction data becomes available.
- Improve personalization and evaluate recommendations with user studies.

## 11. Project Status

Modules 1-5 have been developed, with four recommendation models evaluated using multiple metrics. Hybrid RRF was selected as the final recommendation model based on its overall evaluation performance.