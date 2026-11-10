# Module 5 - Evaluation Report

## 1. Introduction

Module 5 evaluates and compares four content-based recommendation models using Precision@5, Recall@5, MAP@5, NDCG@5, Mean Tag Jaccard and Diversity@5.

The objective is to measure recommendation quality, compare model performance and select a suitable final recommendation approach.

## 2. Evaluation Setup

- Total valid TED Talks: 2550
- Training talks: 2040
- Testing talks: 510
- Train-test split: 80/20
- Random state: 42
- Recommendations per test talk: 5
- Models: TF-IDF, Word2Vec, BERT and Hybrid RRF

All four models passed recommendation integrity validation.

## 3. Evaluation Metrics

- **Precision@5:** Fraction of the top-five recommendations that are relevant.
- **Recall@5:** Fraction of all relevant training talks retrieved in the top five.
- **MAP@5:** Mean Average Precision at five positions.
- **NDCG@5:** Ranking quality using graded Jaccard relevance.
- **Mean Tag Jaccard:** Average topic-tag overlap.
- **Diversity@5:** Average pairwise topic-tag dissimilarity within the top-five recommendations.

Binary relevance is defined as at least one shared topic tag. NDCG uses graded Jaccard relevance.

## 4. Model Comparison

| Model      |   Evaluated_Talks |   Precision_at_5 |   Recall_at_5 |   MAP_at_5 |   NDCG_at_5 |   Mean_Tag_Jaccard |   Diversity_at_5 |
|:-----------|------------------:|-----------------:|--------------:|-----------:|------------:|-------------------:|-----------------:|
| TF-IDF     |               510 |           0.8682 |        0.0077 |     0.8271 |      0.4407 |             0.1717 |           0.8561 |
| Word2Vec   |               510 |           0.8282 |        0.0072 |     0.7795 |      0.3789 |             0.1471 |           0.8749 |
| BERT       |               510 |           0.8894 |        0.0079 |     0.8552 |      0.4682 |             0.1819 |           0.8531 |
| Hybrid RRF |               510 |           0.9149 |        0.0082 |     0.8884 |      0.4923 |             0.19   |           0.8437 |

## 5. Evaluation Results

- **Precision@5:** Hybrid RRF achieved the highest value (0.9149).
- **Recall@5:** Hybrid RRF achieved the highest value (0.0082).
- **MAP@5:** Hybrid RRF achieved the highest value (0.8884).
- **NDCG@5:** Hybrid RRF achieved the highest value (0.4923).
- **Mean Tag Jaccard:** Hybrid RRF achieved the highest value (0.1900).
- **Diversity@5:** Word2Vec achieved the highest value (0.8749).

## 6. Content-Based vs Collaborative Filtering

| Aspect | Content-Based Filtering | Collaborative Filtering |
|---|---|---|
| Input data | TED Talk titles, descriptions, tags and transcripts | User-item interactions such as ratings, clicks and watch history |
| Recommendation approach | Recommends talks based on similarity between their content features | Recommends items using preferences and behaviour of similar users |
| Advantages | Does not require user interaction history; can recommend talks when their content is available | Can discover items from collective user preferences, even when item content is less informative |
| Limitations | May recommend similar topics repeatedly and may provide limited user personalization | Requires sufficient interaction data and may face cold-start and data sparsity problems |
| Project status | Implemented and evaluated using four models | Not implemented or evaluated |
| Project evidence | Four models evaluated on 510 test talks | No user-item interaction dataset available |

Content-based filtering is suitable for this project because the TED Talk dataset contains titles, descriptions, tags and transcripts. These content features allow the system to generate recommendations without requiring user interaction history.

Collaborative filtering could be explored in future work after collecting user ratings, clicks, watch history or other user-item interaction records. Since this data is unavailable, collaborative filtering was not implemented or evaluated. Therefore, no numerical performance comparison with collaborative filtering is claimed.

## 7. Final Model Selection

Hybrid RRF is selected as the final recommendation model. It combines the rankings produced by TF-IDF, Word2Vec and BERT using Reciprocal Rank Fusion (RRF). This allows the system to use complementary information from different text-representation approaches.

Hybrid RRF achieved the highest Precision@5 (0.9149), Recall@5 (0.0082), MAP@5 (0.8884), NDCG@5 (0.4923) and Mean Tag Jaccard (0.1900) among the four evaluated models.

Its ranking-fusion approach is reasonably interpretable because the final ranking is formed from the positions assigned by three identifiable recommendation models. However, it is more complex than using a single model.

Word2Vec achieved the highest Diversity@5 (0.8749). This shows a trade-off between relevance-related measures and recommendation diversity. Hybrid RRF is selected because it provides the strongest overall ranking performance under the current evaluation method, while diversity remains an area for future improvement.

## 8. Limitations

1. Relevance is estimated using topic-tag overlap, not human-labelled relevance.
2. Tag overlap does not directly measure user satisfaction.
3. Topic tags are included in the recommendation input text and are also used to estimate relevance. Therefore, the evaluation may favour models that capture tag-related information and should not be treated as an independent measure of recommendation quality.
4. Collaborative filtering could not be evaluated because user interaction data is unavailable.
5. The results should be interpreted as offline, content-based evaluation results.

## 9. Conclusion

The four content-based recommendation models were evaluated on 510 test talks using six evaluation measures. Hybrid RRF provided the strongest overall ranking results under the selected tag-overlap evaluation method and is selected as the final recommendation model.

Although Word2Vec achieved the highest diversity, Hybrid RRF provided better results across the five relevance-related measures. Future work can include user interaction data, collaborative filtering and human-based evaluation to improve and validate recommendation quality.

## 10. Visualization Files

- `precision_at_5.png`
- `recall_at_5.png`
- `map_at_5.png`
- `ndcg_at_5.png`
- `mean_tag_jaccard.png`
- `diversity_at_5.png`

All plots are saved in the `module5_visualizations` folder.
