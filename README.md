# Personalized TED Talks Recommendation System Using Machine Learning

**Infosys Springboard Virtual Internship 7.0 — AI 4**

A machine-learning-based recommendation system that recommends TED Talks based on content similarity using TF-IDF, Word2Vec, BERT, and a Hybrid Reciprocal Rank Fusion (RRF) approach.

## Project Overview

The project explores different natural language processing and machine learning techniques to build a personalized TED Talks recommendation system.

The system analyzes TED Talk titles, descriptions, tags, and transcripts to identify content similarities and recommend relevant talks.

Four recommendation approaches are developed and evaluated using the same held-out test dataset.

## Objectives

- Collect, clean, and preprocess TED Talk metadata and transcripts.
- Convert textual information into numerical representations.
- Implement content-based recommendation techniques.
- Compare TF-IDF, Word2Vec, BERT, and Hybrid RRF.
- Evaluate recommendation relevance and diversity.
- Identify the strongest approach for further development.

## Technologies Used

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **NLP and Embeddings:** TF-IDF, Word2Vec, BERT
- **Deep Learning Model:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Similarity:** Cosine Similarity
- **Recommendation Fusion:** Reciprocal Rank Fusion (RRF)
- **Development Environment:** Visual Studio Code, Jupyter/Python

## Dataset

The project uses TED Talk metadata and transcript data.

- Total TED Talks: **2,550**
- Preprocessed dataset: `ted_talks_preprocessed.csv`
- Text features include titles, descriptions, tags, and transcripts.
- Missing transcripts are handled during preprocessing.

## Recommendation Approaches

| Approach | Description |
|---|---|
| TF-IDF | Represents talks using weighted term importance |
| Word2Vec | Learns word embeddings and creates talk-level representations |
| BERT | Uses contextual sentence embeddings |
| Hybrid RRF | Combines rankings from all three approaches using Reciprocal Rank Fusion |

The Hybrid RRF approach uses a fusion parameter of **k = 60**.

## Module Progress

- **Module 1:** Dataset understanding, validation, preprocessing, and cleaning.
- **Module 2:** Exploratory data analysis, visualizations, and dataset documentation.
- **Module 3:** Feature engineering and vectorization using TF-IDF, Word2Vec, and BERT.
- **Module 4:** Recommendation engine development, train-test separation, model comparison, and evaluation.

## Module 4 — Evaluation Results

All four approaches were evaluated on the same 510 held-out TED Talks.

| Model | Precision@5 | NDCG@5 | Mean Tag Jaccard | Diversity@5 |
|---|---:|---:|---:|---:|
| TF-IDF | 0.8682 | 0.4407 | 0.1717 | 0.8561 |
| Word2Vec | 0.8220 | 0.3635 | 0.1425 | **0.8745** |
| BERT | 0.8894 | 0.4682 | 0.1819 | 0.8531 |
| **Hybrid RRF** | **0.9153** | **0.4920** | **0.1897** | 0.8446 |

### Key Findings

- Hybrid RRF achieved the highest Precision@5, NDCG@5, and Mean Tag Jaccard.
- Word2Vec achieved the highest Diversity@5.
- Hybrid RRF showed the strongest tag-based relevance among the evaluated approaches.
- All four approaches passed recommendation integrity checks.

**Evaluation note:** Relevance is estimated using overlap between TED Talk topic tags. These results are proxy-based evaluation metrics, not human-labelled relevance or measured user satisfaction.

## Project Structure

```text
TED_Recommendation/
│
├── dataset/
│   ├── ted_main/
│   ├── preprocess_dataset.py
│   ├── recommendation.py
│   ├── bert_recommendation.py
│   ├── module4_word2vec.py
│   ├── module4_train_test.py
│   └── module4_four_model_evaluation.py
│
├── ted_talks_preprocessed.csv
├── module4_test_recommendations.csv
├── module4_hybrid_recommendations.csv
├── module4_four_model_evaluation_details.csv
├── module4_four_model_evaluation_summary.csv
│
├── MODULE4_TRAINING_DOCUMENTATION.md
├── README.md
└── .gitignore
```

## Running the Project

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the required Python libraries.
4. Ensure the preprocessed dataset and required Module 3 model artifacts are available.
5. Run the Module 4 training and recommendation script:

```powershell
python dataset/module4_train_test.py
```

6. Run the four-model evaluation:

```powershell
python dataset/module4_four_model_evaluation.py
```

The evaluation generates detailed and summary CSV reports.

## Limitations

- Evaluation currently uses topic-tag overlap as a relevance proxy.
- Human relevance judgments and real user interaction data are not yet available.
- Collaborative filtering is not implemented because genuine user-item interaction data is unavailable.
- Further evaluation is needed before making claims about real-world personalization.

## Future Improvements

- Collect human relevance judgments for stronger evaluation.
- Explore user feedback and interaction-based recommendations.
- Improve recommendation diversity while preserving relevance.
- Develop an interactive application interface.
- Explore additional hybrid recommendation techniques.

## Project Status

**Modules 1–4:** Implemented and evaluated.

This project is being developed as part of the Infosys Springboard Virtual Internship 7.0 — AI 4.
