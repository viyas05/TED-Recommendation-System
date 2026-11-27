# Personalized TED Talks Recommendation System Using Machine Learning

**Infosys Springboard Virtual Internship 7.0 – AI 4**

## 1. Project Overview

The Personalized TED Talks Recommendation System is a machine-learning-based application that helps users discover relevant TED Talks using content-based recommendation techniques and personalized user preferences.

The system analyses TED Talk titles, descriptions, tags and available transcripts. It combines TF-IDF, Word2Vec and BERT models through Reciprocal Rank Fusion (RRF).

The Streamlit application also personalizes recommendations using user-selected interests and viewing behaviour, including watch history and feedback.

## 2. Project Objectives

- Explore and preprocess TED Talks metadata and transcripts.
- Apply NLP techniques to represent TED Talks as numerical features.
- Develop and evaluate multiple recommendation models.
- Combine complementary recommendation models using Hybrid RRF.
- Build an interactive TED Talks recommendation application.
- Support user preferences, viewing history and feedback.
- Evaluate recommendation relevance and diversity.

## 3. Technologies Used

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF, Word2Vec, BERT |
| Semantic Embeddings | Sentence Transformers |
| Similarity | Cosine Similarity |
| Hybrid Ranking | Reciprocal Rank Fusion |
| Application | Streamlit |
| Authentication | Google OAuth, Authlib |
| Database | SQLite |
| Version Control | Git, GitHub |

## 4. Recommendation Models

1. **TF-IDF:** Represents talks using term frequency and inverse document frequency.
2. **Word2Vec:** Learns word embeddings and creates weighted document representations.
3. **BERT:** Uses pretrained sentence embeddings to capture contextual semantic information.
4. **Hybrid RRF:** Combines rankings from TF-IDF, Word2Vec and BERT using Reciprocal Rank Fusion.

The Hybrid RRF model is used as the primary recommendation approach in the application.

## 5. Project Modules

| Module | Description |
|---|---|
| Module 1 | Dataset understanding and exploration |
| Module 2 | Data cleaning, merging and preprocessing |
| Module 3 | Feature engineering and text vectorization |
| Module 4 | Recommendation engine development and four-model evaluation |
| Module 5 | Recommendation evaluation, analysis and visualization |
| Module 6 | Streamlit application and personalized recommendation experience |

## 6. Module 4 Evaluation Results

The evaluation used an 80:20 train-test split.

- Training talks: 2,040
- Testing talks: 510
- Random state: 42
- Recommendation count: Top 5

### Model comparison

| Model | Precision@5 | NDCG@5 | Mean Tag Jaccard | Diversity@5 |
|---|---:|---:|---:|---:|
| TF-IDF | 0.8682 | 0.4407 | 0.1717 | 0.8561 |
| Word2Vec | 0.8282 | 0.3789 | 0.1471 | **0.8749** |
| BERT | 0.8894 | 0.4682 | 0.1819 | 0.8531 |
| **Hybrid RRF** | **0.9149** | **0.4923** | **0.1900** | 0.8437 |

### Key observations

- Hybrid RRF achieved the highest Precision@5, NDCG@5 and Mean Tag Jaccard.
- Word2Vec achieved the highest Diversity@5.
- Hybrid RRF demonstrated the strongest overall tag-based relevance and ranking performance in this evaluation.

**Evaluation limitation:** TED Talk topic-tag overlap is used as a relevance proxy. These metrics do not represent human-labelled relevance or actual user satisfaction.

For detailed methodology, refer to `dataset/MODULE4_MODEL_EVALUATION_REPORT.md` and `MODULE5_EVALUATION_REPORT.md`.

## 7. Module 6 – Application Features

The project includes an interactive Streamlit application.

### Main features

- **Home:** Discover recommended TED Talks.
- **Explore:** Search and filter talks by topic, speaker and duration.
- **My Watchlist:** Save and manage favourite talks.
- **My History:** View previously watched talks.
- **User Profile:** Manage interests and personalization preferences.
- **Feedback:** Submit recommendation and application feedback.
- **Models:** Learn about the recommendation approaches.
- **About:** View project information.

### Personalization

The application uses:

- Explicit interests selected in the user profile.
- Viewing behaviour and watch history.
- Watchlist selections.
- Positive and negative feedback.

These signals are used to adjust recommendation rankings.

### Additional features

- Google authentication.
- Browser-based voice search using the Web Speech API in supported browsers.
- TED video embedding and playback.
- Transcript display when transcript data is available.
- Semantic search using BERT embeddings.

## 8. Project Structure

```text
TED_Recommendation/
│
├── dataset/
│   ├── recommendation.py
│   ├── bert_recommendation.py
│   ├── module4_train_test.py
│   ├── module4_word2vec.py
│   ├── module4_four_model_evaluation.py
│   ├── module5_evaluation.py
│   ├── module6_all_talk_recommendations.py
│   ├── fetch_ted_thumbnails.py
│   └── MODULE4_MODEL_EVALUATION_REPORT.md
│
├── frontend/
│   ├── home.py
│   └── ted_hero.png
│
├── testing/
│   └── reports/
│       └── FINAL_TESTING_REPORT.md
│
├── module6_all_talk_recommendations.csv
├── ted_talk_thumbnails.csv
├── bert_embeddings.npy
├── bert_titles.npy
├── requirements.txt
├── README.md
└── .gitignore
```

Generated artifacts and local application data may not be included in the repository.

## 9. Installation and Execution

### Step 1: Clone the repository

```powershell
git clone -b student/viyas05 https://github.com/viyas05/TED-Recommendation-System.git
cd TED-Recommendation-System
```

### Step 2: Create a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Prepare required data files

Place the following files in their expected locations:

- `dataset/ted_talks_merged.csv`
- `module6_all_talk_recommendations.csv`
- `bert_embeddings.npy`
- `bert_titles.npy`

The optional thumbnail file is:

- `ted_talk_thumbnails.csv`

The TED dataset and generated embedding files must be obtained or generated separately. They are not included in this repository.

### Step 5: Configure Google authentication

For Google login, configure the required OAuth credentials in Streamlit secrets.

Create `.streamlit/secrets.toml` locally and configure the Google provider according to the Streamlit authentication documentation.

**Never commit OAuth client secrets, private keys or tokens.**

The application also uses local SQLite storage for user information and interactions.

### Step 6: Run the application

```powershell
streamlit run frontend/home.py
```

## 10. Testing

Functional testing covers application workflows such as:

- Application launch and navigation.
- Search and filtering.
- Recommendation display.
- TED video and transcript functionality.
- Watchlist and viewing history.
- User profile and personalization.
- Google authentication.
- Voice search.
- Feedback submission.

Refer to `testing/reports/FINAL_TESTING_REPORT.md` for the testing documentation.

## 11. Limitations

- The recommendation engine is primarily content-based.
- Collaborative filtering is not implemented because sufficient collaborative interaction data is unavailable.
- Topic-tag overlap is an evaluation proxy rather than human relevance assessment.
- BERT semantic search requires the generated embedding files.
- Voice search depends on browser support and microphone permissions.
- Google login requires valid OAuth configuration.

## 12. Future Enhancements

- Improve personalization using additional user interaction signals.
- Explore collaborative filtering when sufficient interaction data becomes available.
- Expand recommendation evaluation using human feedback.
- Improve semantic search and recommendation explanations.
- Extend application testing with additional automated test coverage.

## 13. Project Status

Modules 1–5 cover dataset preparation, NLP feature engineering, recommendation model development and evaluation.

Module 6 provides the interactive Streamlit application with Google authentication, TED Talk discovery, watchlist, viewing history, feedback and personalized recommendations.

The Hybrid RRF model is the primary recommendation approach based on the completed offline evaluation.
