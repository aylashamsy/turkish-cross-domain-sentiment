"""Hyperparameter selection for source-domain baselines."""

import gc

from copy import deepcopy
from itertools import product

import pandas as pd
from ast import literal_eval

from .baseline import (
    create_vectorizer,
    create_logistic_model,
    fit_tfidf,
    transform_tfidf,
    fit_model,
    predict,
    analyze_sparse_matrix
)

from .evaluation import calculate_metrics

def build_experiment_config(
    base_config: dict,
    *,
    ngram_range: tuple[int, int],
    max_features: int,
    C: float
) -> dict:
    """Create an independent configuration for one experiment."""

    experiment_config = deepcopy(base_config)

    experiment_config["tfidf"]["ngram_range"] = list(
        ngram_range
    )

    experiment_config["tfidf"]["max_features"] = (
        max_features
    )

    experiment_config["logistic_regression"]["C"] = C

    return experiment_config

def run_baseline_search(
    domain: str,
    X_train: pd.Series,
    y_train: pd.Series,
    X_val: pd.Series,
    y_val: pd.Series,
    base_config: dict,
    search_config: dict
) -> pd.DataFrame:
    """Run sequential source-domain hyperparameter experiments."""

    search_space = search_config["search_space"]

    results = []

    experiment_id = 0

    tfidf_combinations = list(product(
        search_space["ngram_range"],
        search_space["max_features"]
    ))

    total_experiments = (
        len(tfidf_combinations)
        * len(search_space["C"])
    )

    for ngram_range, max_features in tfidf_combinations:

        tfidf_config = build_experiment_config(
            base_config,
            ngram_range=tuple(ngram_range),
            max_features=max_features,
            C=base_config["logistic_regression"]["C"]
        )

        vectorizer = create_vectorizer(tfidf_config)

        X_train_tfidf, vectorization_time = fit_tfidf(
            vectorizer,
            X_train
        )

        X_val_tfidf, transformation_time = transform_tfidf(
            vectorizer,
            X_val
        )

        matrix_stats = analyze_sparse_matrix(
            X_train_tfidf
        )

        actual_features = len(vectorizer.vocabulary_)

        for C in search_space["C"]:

            experiment_id += 1

            experiment_config = build_experiment_config(
                base_config,
                ngram_range=tuple(ngram_range),
                max_features=max_features,
                C=C
            )

            model = create_logistic_model(
                experiment_config
            )

            training_time = fit_model(
                model,
                X_train_tfidf,
                y_train
            )

            predictions, prediction_time = predict(
                model,
                X_val_tfidf
            )

            metrics = calculate_metrics(
                y_val,
                predictions
            )

            results.append({
                "Experiment ID": experiment_id,
                "Domain": domain,
                "N-gram Range": str(tuple(ngram_range)),
                "Max Features": max_features,
                "Actual Features": actual_features,
                "C": C,
                "Training Samples": len(X_train),
                "Validation Samples": len(X_val),

                "Sparse Memory (MiB)": matrix_stats[
                    "Sparse Memory (MiB)"
                ],

                "Vectorization Time (s)": vectorization_time,
                "Transformation Time (s)": transformation_time,
                "Training Time (s)": training_time,
                "Prediction Time (s)": prediction_time,

                "Optimization Iterations": int(
                    model.n_iter_[0]
                ),

                **metrics
            })

            print(
                f"[{domain}] "
                f"{experiment_id}/{total_experiments} | "
                f"ngram={tuple(ngram_range)} | "
                f"features={max_features} | "
                f"C={C} | "
                f"Macro F1={metrics['Macro F1']:.4f}"
            )

            del model, predictions

        del (
            vectorizer,
            X_train_tfidf,
            X_val_tfidf
        )

        gc.collect()

    return pd.DataFrame(results)

def select_best_configuration(
    results: pd.DataFrame,
    search_config: dict
) -> pd.Series:
    """Select the best configuration using validation metrics."""

    selection_metric = search_config[
        "selection_metric"
    ]

    tie_break_metric = search_config[
        "tie_break_metric"
    ]

    ranked_results = results.sort_values(
        by=[
            selection_metric,
            tie_break_metric,
            "Experiment ID"
        ],
        ascending=[
            False,
            False,
            True
        ]
    )

    return ranked_results.iloc[0].copy()

def build_refinement_search_config(
    best_configuration: pd.Series,
    refinement_config: dict
) -> dict:
    """Build a focused search around a selected configuration."""

    ngram_range = literal_eval(
        best_configuration["N-gram Range"]
    )

    max_features = int(
        best_configuration["Max Features"]
    )

    return {
        "search_space": {
            "C": refinement_config[
                "additional_C_values"
            ],

            "ngram_range": [
                list(ngram_range)
            ],

            "max_features": [
                max_features
            ]
        },

        "selection_metric": refinement_config[
            "selection_metric"
        ],

        "tie_break_metric": refinement_config[
            "tie_break_metric"
        ]
    }