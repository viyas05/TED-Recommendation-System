# Personalized TED Talks Recommendation System

**Infosys Springboard Virtual Internship 7.0 | AI 4**

A machine learning-based project that aims to recommend relevant TED Talks using Natural Language Processing (NLP), text vectorization, and similarity techniques.

## 1. Project Overview

TED Talks cover a wide range of topics, including technology, science, education, business, creativity, and innovation.

Finding talks relevant to a user's interests can be challenging. This project aims to build a personalized recommendation system that analyzes TED Talk content and identifies talks with similar topics and meanings.

The project explores multiple text representation techniques and compares their recommendation results.

## 2. Project Objectives

- Collect and explore the TED Talks dataset.
- Clean and preprocess textual data.
- Perform feature engineering and text vectorization.
- Implement TF-IDF, Word2Vec, and BERT-based representations.
- Calculate similarity between TED Talks.
- Compare different recommendation approaches.
- Develop and evaluate a recommendation engine.

## 3. Technologies and Libraries

| Technology | Application |
|---|---|
| Python | Core programming |
| Pandas | Data processing |
| NumPy | Numerical computations |
| Scikit-learn | TF-IDF and cosine similarity |
| Gensim | Word2Vec |
| Sentence Transformers | BERT embeddings |
| Matplotlib | Data visualization |
| Joblib | Model serialization |
| Git and GitHub | Version control |

## 4. Machine Learning Techniques

### TF-IDF (Term Frequency–Inverse Document Frequency)

Converts textual data into numerical vectors by measuring the importance of words in each document.

### Word2Vec

Learns numerical representations of words based on their surrounding context and generates word embeddings.

### BERT (Bidirectional Encoder Representations from Transformers)

Generates contextual text embeddings to capture the meaning of sentences and documents.

### Cosine Similarity

Measures the similarity between numerical vectors and helps identify related TED Talks.

## 5. Dataset Information

The project uses a TED Talks dataset containing:

- **Total TED Talks:** 2,550
- **Total columns:** 21
- **Text information:** Titles, descriptions, tags, and transcripts.
- **Combined text:** A feature created by combining relevant textual information for recommendation.

A preprocessing stage prepares the textual data for machine learning.

## 6. Project Structure

```text
personalized-ted-talks-recommender/
│
├── dataset/
│   ├── bert_recommendation.py
│   ├── compare_recommendations.py
│   ├── recommendation.py
│   ├── preprocess_dataset.py
│   │
│   └── dataset/
│       └── word2vec_recommendation.py
│
├── explore_dataset.py
├── TED_Talks_Dataset_Documentation.md
├── dataset_documentation.md
├── tag_frequency.png
├── talk_length_distribution.png
├── README.md
├── LICENSE
└── .gitignore
```

**Note:** Dataset files, generated embeddings, and trained model files are excluded from the Git repository.

## 7. Project Workflow

1. Dataset collection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature engineering
5. Text vectorization and embedding generation
6. Similarity calculation
7. Recommendation engine development
8. Model evaluation
9. User interface development

## 8. Current Project Progress

| Module | Description | Status |
|---|---|---|
| Module 1 | Project Introduction and Dataset Collection | Completed |
| Module 2 | Data Preprocessing and Exploratory Data Analysis | Completed |
| Module 3 | Feature Engineering and Vectorization | Implementation completed |
| Module 4 | Developing the Recommendation Engine | In progress |
| Module 5 | Evaluation Metrics | Pending |
| Module 6 | Streamlit User Interface | Pending |
| Module 7 | Integration, Testing and Deployment | Pending |

## 9. Installation and Setup

### Prerequisites

- Python 3.10 or compatible version
- Visual Studio Code or another Python IDE
- Git

### Clone the repository

```bash
git clone https://github.com/springboardmentor620-ai/personalized-ted-talks-recommender.git
```

### Navigate to the project

```bash
cd personalized-ted-talks-recommender
```

### Create a virtual environment

```bash
python -m venv venv
```

### Activate the virtual environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib gensim sentence-transformers joblib
```

**Dataset requirement:** Download or obtain the project dataset separately and place the required files in the paths expected by the Python scripts.

## 10. Expected Outcome

The completed project aims to provide users with relevant TED Talk recommendations based on the content and meaning of their selected talks or interests.

## 11. Project Information

- **Program:** Infosys Springboard Virtual Internship 7.0
- **Batch:** AI 4
- **Project Title:** Personalized TED Talks Recommendation System Using Machine Learning
- **Student:** S Viyas
- **Department:** Electronics and Communication Engineering
- **Institution:** Akshaya College of Engineering and Technology

## 12. Author

**S Viyas**

- GitHub: https://github.com/viyas05
- LinkedIn: https://www.linkedin.com/in/viyas-s-2468ab33a

---

*Developed as part of the Infosys Springboard Virtual Internship 7.0.*
