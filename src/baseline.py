"""Sparse TF-IDF and Logistic Regression for source-domain experiments."""

from collections.abc import Iterable
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def create_vectorizer(config: dict) -> TfidfVectorizer:
    """Resolve JSON values into the original sklearn TF-IDF parameters."""
    params = config["tfidf"].copy()
    params["tokenizer"] = {"whitespace": str.split}[params["tokenizer"]]
    params["dtype"] = {"float64": np.float64}[params["dtype"]]
    params["ngram_range"] = tuple(params["ngram_range"])
    return TfidfVectorizer(**params)


def create_logistic_model(config: dict) -> LogisticRegression:
    """Construct the configured classifier with sklearn's default L2 behavior."""
    return LogisticRegression(**config["logistic_regression"])


def fit_tfidf(
    vectorizer: TfidfVectorizer, train_texts: Iterable[str]
) -> tuple[csr_matrix, float]:
    """Fit on source training texts and return a sparse matrix and seconds."""
    start = perf_counter()
    matrix = vectorizer.fit_transform(train_texts)
    return matrix, perf_counter() - start


def transform_tfidf(
    vectorizer: TfidfVectorizer, texts: Iterable[str]
) -> tuple[csr_matrix, float]:
    """Transform texts with an already-fitted source vocabulary."""
    start = perf_counter()
    matrix = vectorizer.transform(texts)
    return matrix, perf_counter() - start


def fit_model(
    model: LogisticRegression, matrix: csr_matrix, labels: pd.Series
) -> float:
    """Fit on sparse training features and return elapsed seconds."""
    start = perf_counter()
    model.fit(matrix, labels)
    return perf_counter() - start


def predict(
    model: LogisticRegression, matrix: csr_matrix
) -> tuple[np.ndarray, float]:
    """Predict labels from sparse features and return elapsed seconds."""
    start = perf_counter()
    labels = model.predict(matrix)
    return labels, perf_counter() - start


def analyze_sparse_matrix(matrix: csr_matrix) -> dict[str, int | float]:
    """Report matrix density and memory without allocating a dense matrix."""
    rows, columns = matrix.shape
    cells = rows * columns
    nonzero = matrix.nnz
    density = nonzero / cells if cells else 0.0
    sparse_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    dense_bytes = cells * matrix.dtype.itemsize
    return {
        "Rows": rows,
        "Features": columns,
        "Total Cells": cells,
        "Non-zero Values": nonzero,
        "Density (%)": density * 100,
        "Sparsity (%)": (1 - density) * 100,
        "Sparse Memory (MiB)": sparse_bytes / 1024**2,
        "Dense Memory (MiB)": dense_bytes / 1024**2,
        "Memory Reduction (%)": (1 - sparse_bytes / dense_bytes) * 100
        if dense_bytes else 0.0,
    }


def feature_coefficients(
    vectorizer: TfidfVectorizer, model: LogisticRegression
) -> pd.DataFrame:
    """Align the binary classifier's coefficients with feature names."""
    return pd.DataFrame({
        "Feature": vectorizer.get_feature_names_out(),
        "Weight": model.coef_[0],
    })

def train_baseline(
    train_texts: pd.Series,
    train_labels: pd.Series,
    config: dict
) -> tuple:
    """Train a source-domain TF-IDF and Logistic Regression baseline."""

    vectorizer = create_vectorizer(config)

    train_matrix, vectorization_time = fit_tfidf(
        vectorizer,
        train_texts
    )

    model = create_logistic_model(config)

    training_time = fit_model(
        model,
        train_matrix,
        train_labels
    )

    training_info = {
        "Training Samples": len(train_texts),

        "Actual Features": len(
            vectorizer.vocabulary_
        ),

        "Vectorization Time (s)": vectorization_time,

        "Training Time (s)": training_time,

        "Optimization Iterations": int(
            model.n_iter_[0]
        ),

        **analyze_sparse_matrix(train_matrix)
    }

    return vectorizer, model, training_info