import unittest
from copy import deepcopy

import pandas as pd

from src.model_selection import (
    build_experiment_config,
    select_best_configuration,
    build_refinement_search_config
)


class ModelSelectionTests(unittest.TestCase):

    def setUp(self):
        self.config = {
            "tfidf": {
                "ngram_range": [1, 2],
                "max_features": 50000
            },
            "logistic_regression": {
                "C": 1.0
            }
        }

    def test_configuration_preserves_original(self):

        original = deepcopy(self.config)

        result = build_experiment_config(
            self.config,
            ngram_range=(1, 1),
            max_features=20000,
            C=10.0
        )

        self.assertEqual(self.config, original)

        self.assertEqual(
            result["tfidf"]["ngram_range"],
            [1, 1]
        )

        self.assertEqual(
            result["tfidf"]["max_features"],
            20000
        )

        self.assertEqual(
            result["logistic_regression"]["C"],
            10.0
        )

    def test_macro_f1_selection(self):

        results = pd.DataFrame({
            "Experiment ID": [1, 2, 3],
            "Macro F1": [0.80, 0.91, 0.85],
            "Accuracy": [0.81, 0.90, 0.95]
        })

        search_config = {
            "selection_metric": "Macro F1",
            "tie_break_metric": "Accuracy"
        }

        best = select_best_configuration(
            results,
            search_config
        )

        self.assertEqual(
            best["Experiment ID"],
            2
        )

    def test_accuracy_tie_break(self):

        results = pd.DataFrame({
            "Experiment ID": [1, 2, 3],
            "Macro F1": [0.90, 0.90, 0.80],
            "Accuracy": [0.91, 0.95, 0.99]
        })

        search_config = {
            "selection_metric": "Macro F1",
            "tie_break_metric": "Accuracy"
        }

        best = select_best_configuration(
            results,
            search_config
        )

        self.assertEqual(
            best["Experiment ID"],
            2
        )

    def test_refinement_configuration(self):

        selected = pd.Series({
            "N-gram Range": "(1, 2)",
            "Max Features": 50000,
            "C": 10.0
        })

        refinement = {
            "additional_C_values": [20, 50, 100],
            "selection_metric": "Macro F1",
            "tie_break_metric": "Accuracy"
        }

        result = build_refinement_search_config(
            selected,
            refinement
        )

        self.assertEqual(
            result["search_space"]["ngram_range"],
            [[1, 2]]
        )

        self.assertEqual(
            result["search_space"]["max_features"],
            [50000]
        )

        self.assertEqual(
            result["search_space"]["C"],
            [20, 50, 100]
        )


if __name__ == "__main__":
    unittest.main()