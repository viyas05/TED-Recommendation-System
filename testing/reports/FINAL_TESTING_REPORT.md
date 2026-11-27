# FINAL TESTING REPORT

## Personalized TED Talks Recommendation System Using Machine Learning

**Student Name:** S. Viyas

**Testing Stage:** Dataset, Machine Learning and Application Testing

**Application:** Streamlit

---

## 1. Introduction

Testing is an essential stage of a machine learning recommendation system. It verifies the correctness of the dataset, preprocessing pipeline, vectorization techniques, recommendation algorithms and application workflow.

The objective of this testing stage was to validate the TED Talks Recommendation System, evaluate recommendation quality, identify possible limitations and verify the complete application functionality.

## 2. Dataset Testing

**Dataset:** `ted_talks_merged.csv`

| Test ID | Test scenario | Expected result | Actual result | Status |
|---|---|---|---|---|
| DS01 | Verify dataset structure | Valid dataset structure | 2,550 rows and 18 original columns | Pass |
| DS02 | Check duplicate records | No duplicate records | No duplicate rows found | Pass |
| DS03 | Check missing values | Identify missing values | 6 missing speaker occupations and 86 missing transcripts | Pass |
| DS04 | Validate preprocessed dataset | Required processed features available | 2,550 rows, 20 columns | Pass |
| DS05 | Validate combined text | No missing or empty combined text | No missing or empty values | Pass |
| DS06 | Check transcript availability | Identify available transcripts | 2,464 available and 86 missing | Pass |

**Conclusion:** Dataset structure, duplicates, missing values and preprocessed features were checked successfully.

## 3. Data Preprocessing and Vectorization Testing

The preprocessing and vectorization pipeline was checked to ensure that textual information was converted into numerical representations suitable for recommendation generation.

| Test ID | Test scenario | Actual result | Status |
|---|---|---|---|
| PV01 | Text preprocessing | Processed dataset generated successfully | Pass |
| PV02 | TF-IDF vectorizer loading | Vectorizer loaded successfully | Pass |
| PV03 | TF-IDF feature validation | 10,000 features | Pass |
| PV04 | Word2Vec model validation | Model loaded successfully | Pass |
| PV05 | Word2Vec embedding validation | 100-dimensional embeddings | Pass |
| PV06 | BERT embedding validation | 2,550 × 384 embedding matrix | Pass |
| PV07 | Embedding numerical validation | No invalid or non-finite embedding values | Pass |
| PV08 | BERT title alignment | 2,550 titles aligned with embeddings | Pass |

**Conclusion:** The preprocessing and vectorization artifacts were validated successfully.

## 4. Recommendation Engine Testing

Four recommendation approaches were evaluated:

1. TF-IDF
2. Word2Vec
3. BERT
4. Hybrid Reciprocal Rank Fusion (RRF)

### 4.1 Recommendation generation validation

| Test ID | Test scenario | Actual result | Status |
|---|---|---|---|
| RE01 | Generate TF-IDF recommendations | Recommendations generated | Pass |
| RE02 | Generate Word2Vec recommendations | Recommendations generated | Pass |
| RE03 | Generate BERT recommendations | Recommendations generated | Pass |
| RE04 | Generate Hybrid RRF recommendations | Recommendations generated | Pass |
| RE05 | Validate recommendation ranking | Ranked recommendation outputs generated | Pass |
| RE06 | Validate self-recommendations | No self-recommendations found | Pass |
| RE07 | Validate duplicate recommendations | No duplicate source/recommended pairs found | Pass |
| RE08 | Validate recommendation count | Five recommendations per source talk | Pass |
| RE09 | Validate recommendation output | 12,750 rows for 2,550 talks | Pass |
| RE10 | Validate missing output values | No missing values found | Pass |
| RE11 | Validate recommendation titles | All titles matched the dataset after whitespace normalization | Pass |

### 4.2 Recommendation quality evaluation

The four models were evaluated using a 510-talk test set.

| Model | Precision@5 | NDCG@5 |
|---|---:|---:|
| TF-IDF | 0.8682 | 0.4407 |
| Word2Vec | 0.8282 | 0.3789 |
| BERT | 0.8894 | 0.4682 |
| Hybrid RRF | **0.9149** | **0.4923** |

Additional evaluation metrics:

| Model | Recall@5 | MAP@5 |
|---|---:|---:|
| TF-IDF | 0.0077 | 0.8271 |
| Word2Vec | 0.0072 | 0.7795 |
| BERT | 0.0079 | 0.8552 |
| Hybrid RRF | **0.0082** | **0.8884** |

**Observation:** Hybrid RRF achieved the highest Precision@5, NDCG@5, Recall@5 and MAP@5 among the four evaluated models.

Word2Vec achieved the highest Diversity@5.

### 4.3 Recommendation evaluation methodology

- The dataset was divided into 80% training data and 20% testing data.
- The split contained 2,040 training talks and 510 testing talks.
- Cosine similarity was used to compare numerical representations.
- Reciprocal Rank Fusion combined the rankings produced by TF-IDF, Word2Vec and BERT.
- The recommendation lists were checked for ranking, duplicates and self-recommendations.

**Evaluation limitation:** Tag overlap using Jaccard similarity was used as a proxy for relevance. It does not replace human evaluation of recommendation quality.

## 5. Streamlit Application Testing

The Streamlit application was tested for its major features and complete user workflow.

| Test ID | Feature | Expected behaviour | Actual result | Status |
|---|---|---|---|---|
| UI01 | Login | User authentication works | Confirmed working | Pass |
| UI02 | Home page | Home page loads correctly | Confirmed working | Pass |
| UI03 | Search | Search returns relevant talks | Confirmed working | Pass |
| UI04 | Voice search | Voice input works | Confirmed working | Pass |
| UI05 | Recommendations | Recommendations displayed correctly | Confirmed working | Pass |
| UI06 | Explore | Search and filters work | Confirmed working | Pass |
| UI07 | Video playback | TED video playback and fullscreen work | Confirmed working | Pass |
| UI08 | Transcript | Transcript displayed where available | Confirmed working | Pass |
| UI09 | Watchlist | Add and remove functionality works | Confirmed working | Pass |
| UI10 | History | Watch history works | Confirmed working | Pass |
| UI11 | Feedback | Feedback submission works | Confirmed working | Pass |
| UI12 | Models | Model comparison page works | Confirmed working | Pass |
| UI13 | About | About page loads correctly | Confirmed working | Pass |

**Note:** These 13 application feature checks were confirmed by the developer. Separate execution logs and screenshots are still to be collected.

## 6. Module 6 Natural-Language Recommendation Testing

A natural-language search feature was added to the Home page's recommendation section.

The feature uses Sentence-BERT (`all-MiniLM-L6-v2`) to identify semantically related TED Talks. Users select a relevant talk from the suggested results, after which the existing Hybrid RRF recommendation engine retrieves five recommendations.

| Test ID | Test scenario | Actual result | Status |
|---|---|---|---|
| TC01 | How to become a topper | Worked correctly | Pass |
| TC02 | How to improve memory | Worked correctly | Pass |
| TC03 | Artificial Intelligence | Worked correctly | Pass |
| TC04 | How to overcome fear | Worked correctly | Pass |
| TC05 | Empty search and original dropdown | Worked correctly | Pass |
| TC06 | Display five recommendations | Five recommendations displayed | Pass |
| TC07 | Change selected talk | Recommendations updated correctly | Pass |
| TC08 | Repeat selection | No crash or duplicate recommendations reported | Pass |

**Result:** 8 out of 8 functional test cases passed.

## 7. Issues and Limitations

The following limitations were identified during evaluation:

1. Some TED Talks do not contain transcripts.
2. Recommendation relevance is evaluated using tag overlap rather than direct human feedback.
3. Recall@5 is relatively low because only five talks are retrieved from a large candidate collection.
4. Semantic search suggestions should be reviewed by the user before generating recommendations.
5. Recommendation quality can be improved further using explicit user ratings and interaction data.

## 8. Possible Future Improvements

- Introduce user-based collaborative filtering when sufficient interaction data is available.
- Improve recommendation quality using user feedback.
- Add more comprehensive relevance evaluation using human judgements.
- Improve handling of missing transcripts and metadata.
- Expand the recommendation engine with additional semantic features.

## 9. Overall Testing Summary

| Testing area | Current result |
|---|---|
| Dataset testing | Completed |
| Preprocessing and vectorization | Completed |
| Recommendation engine validation | Completed |
| Four-model evaluation | Completed |
| Module 6 natural-language functional testing | 8/8 passed |
| Streamlit feature regression | 13 features user-confirmed working |
| Consolidated screenshots | Pending collection |
| GitHub final testing update | Pending verification |

## 10. Final Conclusion

The Personalized TED Talks Recommendation System was tested across dataset validation, text preprocessing, vectorization, recommendation generation, model evaluation and Streamlit application functionality.

The Hybrid RRF model achieved the strongest overall results among the four evaluated recommendation approaches based on the selected evaluation metrics.

The Streamlit application features and newly added natural-language recommendation functionality were also tested successfully.

The project demonstrates an integrated machine learning recommendation workflow using TF-IDF, Word2Vec, BERT and Hybrid Reciprocal Rank Fusion.

**Final documentation and submission evidence will be completed after collecting screenshots and verifying the GitHub branch update.**