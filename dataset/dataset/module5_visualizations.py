
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# MODULE 5 - VISUALIZATION AND REPORT GENERATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

SUMMARY_FILE = PROJECT_DIR / "module5_evaluation_summary.csv"

OUTPUT_DIR = PROJECT_DIR / "module5_visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = PROJECT_DIR / "MODULE5_EVALUATION_REPORT.md"

MODEL_ORDER = ["TF-IDF", "Word2Vec", "BERT", "Hybrid RRF"]

METRICS = {
    "Precision_at_5": {
        "title": "Precision@5 Comparison",
        "ylabel": "Precision@5",
        "filename": "precision_at_5.png",
    },
    "Recall_at_5": {
        "title": "Recall@5 Comparison",
        "ylabel": "Recall@5",
        "filename": "recall_at_5.png",
    },
    "MAP_at_5": {
        "title": "MAP@5 Comparison",
        "ylabel": "MAP@5",
        "filename": "map_at_5.png",
    },
    "NDCG_at_5": {
        "title": "NDCG@5 Comparison",
        "ylabel": "NDCG@5",
        "filename": "ndcg_at_5.png",
    },
    "Mean_Tag_Jaccard": {
        "title": "Mean Tag Jaccard Comparison",
        "ylabel": "Mean Tag Jaccard",
        "filename": "mean_tag_jaccard.png",
    },
    "Diversity_at_5": {
        "title": "Diversity@5 Comparison",
        "ylabel": "Diversity@5",
        "filename": "diversity_at_5.png",
    },
}


def main():

    print("=" * 65)
    print("MODULE 5 - VISUALIZATION AND REPORT GENERATION")
    print("=" * 65)

    # 1. Check and load evaluation results
    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"Missing evaluation summary: {SUMMARY_FILE}"
        )

    results = pd.read_csv(SUMMARY_FILE)

    required_columns = [
        "Model",
        "Evaluated_Talks",
        *METRICS.keys(),
    ]

    missing = [
        column for column in required_columns
        if column not in results.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    missing_models = [
        model for model in MODEL_ORDER
        if model not in results["Model"].values
    ]

    if missing_models:
        raise ValueError(
            f"Missing recommendation models: {missing_models}"
        )

    results = (
        results
        .set_index("Model")
        .loc[MODEL_ORDER]
        .reset_index()
    )

    if results["Evaluated_Talks"].nunique() != 1:
        raise ValueError(
            "Models have different evaluation counts."
        )

    print("\nEvaluation summary loaded: PASS")
    print(f"Models: {len(results)}")
    print(
        f"Test talks per model: "
        f"{results['Evaluated_Talks'].iloc[0]}"
    )

    # 2. Generate individual metric plots
    print("\nGenerating evaluation plots...")

    for metric, details in METRICS.items():

        plt.figure(figsize=(9, 5))

        values = results[metric]

        bars = plt.bar(
            results["Model"],
            values
        )

        plt.title(details["title"])
        plt.xlabel("Recommendation Model")
        plt.ylabel(details["ylabel"])
        plt.xticks(rotation=15)
        plt.grid(axis="y", alpha=0.3)

        for bar, value in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.4f}",
                ha="center",
                va="bottom"
            )

        plt.tight_layout()

        output_path = OUTPUT_DIR / details["filename"]

        plt.savefig(
            output_path,
            dpi=300
        )

        plt.close()

        print(f"PASS: {output_path.name}")

    # 3. Identify the best model for each metric
    higher_is_better = list(METRICS.keys())

    best_models = {}

    for metric in higher_is_better:

        best_index = results[metric].idxmax()

        best_models[metric] = results.loc[
            best_index, "Model"
        ]

    # 4. Build model comparison table
    comparison_table = results[
        ["Model", "Evaluated_Talks", *METRICS.keys()]
    ].copy()

    for column in METRICS:

        comparison_table[column] = (
            comparison_table[column].map(
                lambda value: f"{value:.4f}"
            )
        )

    # 5. Generate Markdown evaluation report
    report_lines = [
        "# Module 5 - Evaluation Report",
        "",
        "## 1. Introduction",
        "",
        "Module 5 evaluates and compares four content-based "
        "recommendation models using Precision@5, Recall@5, "
        "MAP@5, NDCG@5, Mean Tag Jaccard and Diversity@5.",
        "",
        "The objective is to measure recommendation quality, "
        "compare model performance and select a suitable final "
        "recommendation approach.",
        "",
        "## 2. Evaluation Setup",
        "",
        "- Total valid TED Talks: 2550",
        "- Training talks: 2040",
        "- Testing talks: 510",
        "- Train-test split: 80/20",
        "- Random state: 42",
        "- Recommendations per test talk: 5",
        "- Models: TF-IDF, Word2Vec, BERT and Hybrid RRF",
        "",
        "All four models passed recommendation integrity validation.",
        "",
        "## 3. Evaluation Metrics",
        "",
        "- **Precision@5:** Fraction of the top-five "
        "recommendations that are relevant.",
        "- **Recall@5:** Fraction of all relevant training talks "
        "retrieved in the top five.",
        "- **MAP@5:** Mean Average Precision at five positions.",
        "- **NDCG@5:** Ranking quality using graded Jaccard relevance.",
        "- **Mean Tag Jaccard:** Average topic-tag overlap.",
        "- **Diversity@5:** Average pairwise topic-tag dissimilarity "
        "within the top-five recommendations.",
        "",
        "Binary relevance is defined as at least one shared topic tag. "
        "NDCG uses graded Jaccard relevance.",
        "",
        "## 4. Model Comparison",
        "",
        comparison_table.to_markdown(index=False),
        "",
        "## 5. Evaluation Results",
        "",
    ]

    metric_labels = {
        "Precision_at_5": "Precision@5",
        "Recall_at_5": "Recall@5",
        "MAP_at_5": "MAP@5",
        "NDCG_at_5": "NDCG@5",
        "Mean_Tag_Jaccard": "Mean Tag Jaccard",
        "Diversity_at_5": "Diversity@5",
    }

    for metric, label in metric_labels.items():

        best_model = best_models[metric]

        best_value = results.loc[
            results["Model"] == best_model, metric
        ].iloc[0]

        report_lines.append(
            f"- **{label}:** {best_model} achieved the highest "
            f"value ({best_value:.4f})."
        )

    # 6. Content-Based vs Collaborative Filtering
    report_lines.extend([
        "",
        "## 6. Content-Based vs Collaborative Filtering",
        "",
        "| Aspect | Content-Based Filtering | Collaborative Filtering |",
        "|---|---|---|",
        "| Input data | TED Talk titles, descriptions, tags and transcripts | User-item interactions such as ratings, clicks and watch history |",
        "| Recommendation approach | Recommends talks based on similarity between their content features | Recommends items using preferences and behaviour of similar users |",
        "| Advantages | Does not require user interaction history; can recommend talks when their content is available | Can discover items from collective user preferences, even when item content is less informative |",
        "| Limitations | May recommend similar topics repeatedly and may provide limited user personalization | Requires sufficient interaction data and may face cold-start and data sparsity problems |",
        "| Project status | Implemented and evaluated using four models | Not implemented or evaluated |",
        "| Project evidence | Four models evaluated on 510 test talks | No user-item interaction dataset available |",
        "",
        "Content-based filtering is suitable for this project because "
        "the TED Talk dataset contains titles, descriptions, tags and "
        "transcripts. These content features allow the system to "
        "generate recommendations without requiring user interaction "
        "history.",
        "",
        "Collaborative filtering could be explored in future work "
        "after collecting user ratings, clicks, watch history or other "
        "user-item interaction records. Since this data is unavailable, "
        "collaborative filtering was not implemented or evaluated. "
        "Therefore, no numerical performance comparison with "
        "collaborative filtering is claimed.",
        "",
        "## 7. Final Model Selection",
        "",
        "Hybrid RRF is selected as the final recommendation model. "
        "It combines the rankings produced by TF-IDF, Word2Vec and "
        "BERT using Reciprocal Rank Fusion (RRF). This allows the "
        "system to use complementary information from different "
        "text-representation approaches.",
        "",
        "Hybrid RRF achieved the highest Precision@5 (0.9149), "
        "Recall@5 (0.0082), MAP@5 (0.8884), NDCG@5 (0.4923) "
        "and Mean Tag Jaccard (0.1900) among the four evaluated models.",
        "",
        "Its ranking-fusion approach is reasonably interpretable "
        "because the final ranking is formed from the positions "
        "assigned by three identifiable recommendation models. "
        "However, it is more complex than using a single model.",
        "",
        "Word2Vec achieved the highest Diversity@5 (0.8749). "
        "This shows a trade-off between relevance-related measures "
        "and recommendation diversity. Hybrid RRF is selected "
        "because it provides the strongest overall ranking "
        "performance under the current evaluation method, while "
        "diversity remains an area for future improvement.",
        "",
        "## 8. Limitations",
        "",
        "1. Relevance is estimated using topic-tag overlap, not "
        "human-labelled relevance.",
        "2. Tag overlap does not directly measure user satisfaction.",
        "3. Topic tags are included in the recommendation input text "
        "and are also used to estimate relevance. Therefore, the "
        "evaluation may favour models that capture tag-related "
        "information and should not be treated as an independent "
        "measure of recommendation quality.",
        "4. Collaborative filtering could not be evaluated because "
        "user interaction data is unavailable.",
        "5. The results should be interpreted as offline, "
        "content-based evaluation results.",
        "",
        "## 9. Conclusion",
        "",
        "The four content-based recommendation models were evaluated "
        "on 510 test talks using six evaluation measures. Hybrid RRF "
        "provided the strongest overall ranking results under the "
        "selected tag-overlap evaluation method and is selected as "
        "the final recommendation model.",
        "",
        "Although Word2Vec achieved the highest diversity, Hybrid RRF "
        "provided better results across the five relevance-related "
        "measures. Future work can include user interaction data, "
        "collaborative filtering and human-based evaluation to "
        "improve and validate recommendation quality.",
        "",
        "## 10. Visualization Files",
        "",
    ])

    # 7. Add visualization filenames
    for details in METRICS.values():

        report_lines.append(
            f"- `{details['filename']}`"
        )

    report_lines.extend([
        "",
        "All plots are saved in the `module5_visualizations` folder.",
        "",
    ])

    # 8. Save the report
    REPORT_FILE.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("\nReport generated:")
    print(REPORT_FILE)

    print("\nVisualization folder:")
    print(OUTPUT_DIR)

    print("\n" + "=" * 65)
    print("MODULE 5 VISUALIZATION AND REPORT GENERATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
