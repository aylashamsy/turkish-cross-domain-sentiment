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
