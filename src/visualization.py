"""Exploratory, vocabulary, and baseline figures used by the notebooks."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


DOMAIN_COLORS = {
    "Movie Review": "#4C72B0",
    "Hotel Review": "#DD8452",
}

SENTIMENT_COLORS = {
    "Positive": "#55A868",
    "Negative": "#C44E52",
}



def plot_domain_distribution(df: pd.DataFrame, figures_dir: Path) -> None:
    """Draw the domain distribution figure."""
    domain_counts = df["Type"].value_counts()

    fig, ax = plt.subplots()

    bars = ax.bar(
        domain_counts.index,
        domain_counts.values,
        color=[DOMAIN_COLORS[x] for x in domain_counts.index]
    )

    ax.bar_label(bars, padding=5)

    ax.set_title("Distribution of Reviews by Domain")
    ax.set_xlabel("Domain")
    ax.set_ylabel("Number of Reviews")
    ax.set_ylim(0, domain_counts.max() * 1.15)

    plt.tight_layout()

    plt.savefig(
        figures_dir / "01_domain_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


def plot_sentiment_distribution(df: pd.DataFrame, figures_dir: Path) -> None:
    """Draw the sentiment distribution figure."""
    fig, ax = plt.subplots()

    sns.countplot(
        data=df,
        x="Type",
        hue="Class",
        order=["Movie Review", "Hotel Review"],
        hue_order=["Positive", "Negative"],
        palette=SENTIMENT_COLORS,
        ax=ax
    )

    for container in ax.containers:
        ax.bar_label(container, padding=3)

    ax.set_title("Sentiment Distribution by Domain")
    ax.set_xlabel("Domain")
    ax.set_ylabel("Number of Reviews")
    ax.set_ylim(0, 30000)
    ax.legend(title="Sentiment")

    plt.tight_layout()

    plt.savefig(
        figures_dir / "02_sentiment_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


def plot_word_distribution(df: pd.DataFrame, figures_dir: Path) -> None:
    """Draw the word distribution figure."""
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.histplot(
        data=df,
        x="word_count",
        hue="Type",
        palette=DOMAIN_COLORS,
        bins=100,
        stat="density",
        common_norm=False,
        element="step",
        alpha=0.35,
        ax=ax
    )

    ax.set_xlim(0, 500)

    ax.set_title("Word Count Distribution by Domain")
    ax.set_xlabel("Number of Words")
    ax.set_ylabel("Density")

    plt.tight_layout()

    plt.savefig(
        figures_dir / "03_word_count_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


def plot_review_boxplot(df: pd.DataFrame, figures_dir: Path) -> None:
    """Draw the review boxplot figure."""
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.boxplot(
        data=df,
        x="Type",
        y="word_count",
        hue="Type",
        palette=DOMAIN_COLORS,
        legend=False,
        ax=ax
    )

    ax.set_title("Review Length Boxplot by Domain")
    ax.set_xlabel("Domain")
    ax.set_ylabel("Number of Words")

    plt.tight_layout()

    plt.savefig(
        figures_dir / "04_word_count_boxplot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


def plot_top_words(filtered_counters: dict, figures_dir: Path) -> None:
    """Draw the top words figure."""
    for i, (domain, counter) in enumerate(
        filtered_counters.items(), start=5
    ):

        top_words = pd.DataFrame(
            counter.most_common(20),
            columns=["Word", "Frequency"]
        )

        fig, ax = plt.subplots(figsize=(10, 7))

        sns.barplot(
            data=top_words,
            x="Frequency",
            y="Word",
            color=DOMAIN_COLORS[domain],
            ax=ax
        )

        ax.set_title(f"Top 20 Words â€” {domain}")
        ax.set_xlabel("Word Frequency")
        ax.set_ylabel("Word")

        plt.tight_layout()

        plt.savefig(
            figures_dir / f"{i:02d}_{domain.lower().replace(' ', '_')}_words.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()


def plot_sequence_coverage(coverage_df: pd.DataFrame, figures_dir: Path) -> None:
    """Draw the sequence coverage figure."""
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.lineplot(
        data=coverage_df,
        x="Max Length",
        y="Coverage (%)",
        hue="Domain",
        palette=DOMAIN_COLORS,
        marker="o",
        ax=ax
    )

    ax.axvline(
        x=256,
        linestyle="--",
        color="gray",
        label="Candidate Length = 256"
    )

    ax.set_title("Sequence Length Coverage by Domain")
    ax.set_xlabel("Maximum Sequence Length")
    ax.set_ylabel("Coverage (%)")
    ax.set_ylim(50, 102)
    ax.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir / "07_sequence_length_coverage.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


def plot_vocabulary_coverage(
    vocabulary_coverage_df: pd.DataFrame, results_dir: Path
) -> None:
    """Draw the vocabulary coverage figure."""
    fig, ax = plt.subplots(figsize=(9, 5))

    sns.lineplot(
        data=vocabulary_coverage_df,
        x="Vocabulary Size",
        y="Coverage (%)",
        hue="Domain",
        marker="o",
        ax=ax
    )

    ax.set_title("Training Vocabulary Coverage")
    ax.set_xlabel("Maximum Vocabulary Size")
    ax.set_ylabel("Token Coverage (%)")

    plt.tight_layout()

    plt.savefig(
        results_dir / "training_vocabulary_coverage.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


def plot_confusion_matrix(matrix: np.ndarray, title: str) -> None:
    """Draw the confusion matrix figure."""
    plt.figure(figsize=(6, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"]
    )

    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.tight_layout()
    plt.show()


def plot_coefficients(top_features: pd.DataFrame, title: str, path: Path) -> None:
    """Draw the coefficients figure."""
    colors = [
        "indianred" if weight < 0 else "seagreen"
        for weight in top_features["Weight"]
    ]

    fig, ax = plt.subplots(figsize=(10, 12))

    ax.barh(
        top_features["Feature"],
        top_features["Weight"],
        color=colors
    )

    ax.axvline(0, color="black", linewidth=1)

    ax.set_title(
        title
    )

    ax.set_xlabel("Learned Coefficient")
    ax.set_ylabel("Feature")

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)
    
def plot_shared_coefficients(
    comparison_df: pd.DataFrame,
    path: Path
) -> None:
    
    """Compare shared feature coefficients across domains."""

    plot_df = (
        comparison_df
        .set_index("Feature")
        .dropna()
    )

    ax = plot_df.plot(
        kind="barh",
        figsize=(10, 8),
        color=["#4C72B0", "#DD8452"]
    )

    ax.axvline(0, color="black", linewidth=1)

    ax.set_title(
        "Shared Feature Coefficients Across Domains"
    )

    ax.set_xlabel("Learned Coefficient")
    ax.set_ylabel("Feature")
    ax.legend(["Movie", "Hotel"])

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(ax.figure)
        
def plot_c_parameter_effect(
    results: pd.DataFrame,
    path: Path
) -> None:
    """Visualize the effect of C across TF-IDF configurations."""

    summary = (
        results
        .groupby(["Domain", "C"])["Macro F1"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.lineplot(
        data=summary,
        x="C",
        y="Macro F1",
        hue="Domain",
        marker="o",
        palette={
            "Movie": "#4C72B0",
            "Hotel": "#DD8452"
        },
        ax=ax
    )

    ax.set_xscale("log")

    ax.set_title(
        "Effect of Regularization Parameter C"
    )

    ax.set_xlabel("C (Log Scale)")
    ax.set_ylabel("Mean Validation Macro F1")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)
    
def plot_hyperparameter_heatmaps(
    results: pd.DataFrame,
    path: Path
) -> None:
    """Visualize validation scores for all search combinations."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(17, 7)
    )

    vmin = results["Macro F1"].min()
    vmax = results["Macro F1"].max()

    for ax, domain in zip(axes, ["Movie", "Hotel"]):

        domain_results = results.loc[
            results["Domain"] == domain
        ]

        heatmap_data = domain_results.pivot(
            index=["N-gram Range", "Max Features"],
            columns="C",
            values="Macro F1"
        )

        sns.heatmap(
            heatmap_data,
            annot=True,
            fmt=".4f",
            cmap="YlGnBu",
            vmin=vmin,
            vmax=vmax,
            ax=ax
        )

        ax.set_title(f"{domain} Hyperparameter Search")
        ax.set_xlabel("C")
        ax.set_ylabel("TF-IDF Configuration")

    fig.suptitle(
        "Validation Macro F1 Across Hyperparameter Configurations"
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)            
    

def plot_baseline_performance_matrix(
    results: pd.DataFrame,
    path: Path,
    metric: str = "Macro F1"
) -> None:
    """Visualize in-domain and cross-domain performance."""

    matrix = results.pivot(
        index="Source Domain",
        columns="Target Domain",
        values=metric
    ).reindex(
        index=["Movie", "Hotel"],
        columns=["Movie", "Hotel"]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".4f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        square=True,
        ax=ax
    )

    ax.set_title(
        f"Logistic Regression Performance - {metric}"
    )

    ax.set_xlabel("Target Domain (Test)")
    ax.set_ylabel("Source Domain (Training)")

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)    
    
def plot_baseline_metrics(
    results: pd.DataFrame,
    path: Path
) -> None:
    """Compare classification metrics across experiments."""

    plot_df = results.copy()

    plot_df["Experiment"] = (
        plot_df["Source Domain"]
        + " -> "
        + plot_df["Target Domain"]
    )

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "Macro F1"
    ]

    plot_df = plot_df.melt(
        id_vars="Experiment",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score"
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    sns.barplot(
        data=plot_df,
        x="Experiment",
        y="Score",
        hue="Metric",
        ax=ax
    )

    ax.set_ylim(0, 1.05)
    ax.set_title("Logistic Regression Test Performance")
    ax.set_xlabel("Evaluation Scenario")
    ax.set_ylabel("Score")

    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)
    
def plot_domain_transfer_drop(
    results: pd.DataFrame,
    path: Path
) -> None:
    """Compare in-domain and cross-domain Macro F1."""

    plot_df = results.melt(
        id_vars="Source Domain",
        value_vars=[
            "In-domain Macro F1",
            "Cross-domain Macro F1"
        ],
        var_name="Evaluation Type",
        value_name="Macro F1"
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.barplot(
        data=plot_df,
        x="Source Domain",
        y="Macro F1",
        hue="Evaluation Type",
        palette=["#4C72B0", "#DD8452"],
        ax=ax
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.4f",
            padding=3
        )

    ax.set_ylim(0, 1.1)
    ax.set_title("Cross-domain Performance Drop")
    ax.set_xlabel("Source Domain")
    ax.set_ylabel("Macro F1")

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)
    
def plot_oov_comparison(
    results: pd.DataFrame,
    path: Path
) -> None:
    """Compare token coverage and OOV rates."""

    plot_df = results.copy()

    plot_df["Experiment"] = (
        plot_df["Source Domain"]
        + " -> "
        + plot_df["Target Domain"]
    )

    plot_df = plot_df.set_index("Experiment")

    columns = [
        "Token Coverage (%)",
        "Token OOV Rate (%)"
    ]

    ax = plot_df[columns].plot(
        kind="barh",
        stacked=True,
        figsize=(10, 5),
        color=["#4C72B0", "#DD8452"]
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f%%",
            label_type="center"
        )

    ax.set_xlim(0, 100)
    ax.set_title("Token Coverage and OOV Rates")
    ax.set_xlabel("Percentage (%)")
    ax.set_ylabel("Evaluation Scenario")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2
    )

    fig = ax.figure
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)
    
def plot_coverage_performance(
    results: pd.DataFrame,
    path: Path
) -> None:
    """Visualize descriptive coverage-performance relationships."""

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.scatterplot(
        data=results,
        x="Token Coverage (%)",
        y="Macro F1",
        hue="Source Domain",
        style="Experiment Type",
        s=150,
        ax=ax
    )

    for _, row in results.iterrows():

        label = (
            row["Source Domain"]
            + " -> "
            + row["Target Domain"]
        )

        ax.annotate(
            label,
            (
                row["Token Coverage (%)"],
                row["Macro F1"]
            ),
            xytext=(7, 7),
            textcoords="offset points"
        )

    ax.set_xlim(55, 100)
    ax.set_ylim(0.6, 1.05)

    ax.set_title(
        "Vocabulary Coverage and Classification Performance"
    )

    ax.set_ylabel("Macro F1")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)          
    
def plot_final_confusion_matrices(
    matrices: dict,
    path: Path
) -> None:
    """Compare row-normalized confusion matrices."""

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 10)
    )

    for ax, (title, matrix) in zip(
        axes.flat,
        matrices.items()
    ):

        normalized = (
            matrix
            / matrix.sum(axis=1, keepdims=True)
        ) * 100

        annotations = np.array([
            [
                f"{matrix[i, j]}\n({normalized[i, j]:.2f}%)"
                for j in range(2)
            ]
            for i in range(2)
        ])

        sns.heatmap(
            normalized,
            annot=annotations,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            square=True,
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"],
            ax=ax
        )

        ax.set_title(title)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.suptitle(
        "Logistic Regression Confusion Matrices"
    )

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)          