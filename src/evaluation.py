"""Metrics for binary sentiment classification."""

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import pandas as pd

from .baseline import (
    transform_tfidf,
    predict
)


def calculate_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Compute positive-class and macro metrics with zero for undefined scores."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "F1-score": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "Macro Precision": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "Macro Recall": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "Macro F1": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        )
    }


def sentiment_report(y_true: ArrayLike, y_pred: ArrayLike) -> str:
    """Format a report with negative then positive labels."""
    return classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["Negative", "Positive"],
        digits=4, zero_division=0,
    )


def sentiment_confusion_matrix(
    y_true: ArrayLike, y_pred: ArrayLike
) -> np.ndarray:
    """Return a confusion matrix ordered by negative and positive labels."""
    return confusion_matrix(y_true, y_pred, labels=[0, 1])

def evaluate_baseline(
    vectorizer,
    model,
    texts: pd.Series,
    labels: pd.Series,
    *,
    source_domain: str,
    target_domain: str,
    partition: str = "Test"
) -> tuple:
    """Evaluate a fitted baseline without learning from target data."""

    matrix, transformation_time = transform_tfidf(
        vectorizer,
        texts
    )

    predictions, prediction_time = predict(
        model,
        matrix
    )

    metrics = calculate_metrics(
        labels,
        predictions
    )

    confusion = sentiment_confusion_matrix(
        labels,
        predictions
    )

    experiment_type = (
        "In-domain"
        if source_domain == target_domain
        else "Cross-domain"
    )

    results = {
        "Model": "Logistic Regression",
        "Source Domain": source_domain,
        "Target Domain": target_domain,
        "Experiment Type": experiment_type,
        "Partition": partition,
        "Evaluation Samples": len(texts),
        "Vocabulary Size": len(vectorizer.vocabulary_),
        "Transformation Time (s)": transformation_time,
        "Prediction Time (s)": prediction_time,

        **metrics
    }

    return results, predictions, confusion