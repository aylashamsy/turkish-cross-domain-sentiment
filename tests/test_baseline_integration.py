import unittest

import numpy as np
import pandas as pd

from src.config import CONFIG_DIR
from src.data_loader import load_config
from src.baseline import train_baseline
from src.evaluation import evaluate_baseline


class BaselineIntegrationTests(unittest.TestCase):

    def test_training_and_cross_domain_evaluation(self):

        config = load_config(
            CONFIG_DIR / "baseline_config.json"
        )

        train_texts = pd.Series([
            "film güzel",
            "film güzel harika",
            "film kötü",
            "film kötü berbat"
        ])

        train_labels = pd.Series([
            1, 1, 0, 0
        ])

        vectorizer, model, info = train_baseline(
            train_texts,
            train_labels,
            config
        )

        original_vocab = vectorizer.vocabulary_.copy()
        original_idf = vectorizer.idf_.copy()
        original_weights = model.coef_.copy()
        original_intercept = model.intercept_.copy()

        results, predictions, matrix = evaluate_baseline(
            vectorizer=vectorizer,
            model=model,
            texts=pd.Series([
                "otel güzel",
                "otel kötü"
            ]),
            labels=pd.Series([1, 0]),
            source_domain="Movie",
            target_domain="Hotel"
        )

        self.assertEqual(len(predictions), 2)
        self.assertEqual(matrix.sum(), 2)

        self.assertEqual(
            results["Experiment Type"],
            "Cross-domain"
        )

        self.assertEqual(
            vectorizer.vocabulary_,
            original_vocab
        )

        np.testing.assert_array_equal(
            vectorizer.idf_,
            original_idf
        )

        np.testing.assert_array_equal(
            model.coef_,
            original_weights
        )

        np.testing.assert_array_equal(
            model.intercept_,
            original_intercept
        )


if __name__ == "__main__":
    unittest.main()