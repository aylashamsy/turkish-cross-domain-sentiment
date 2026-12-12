import unittest

import pandas as pd

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from src.text_analysis import (
    analyze_token_coverage,
    analyze_feature_coverage,
    evaluate_vocabulary_coverage
)


class VocabularyAnalysisTests(unittest.TestCase):

    def setUp(self):

        self.vectorizer = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 1)
        )

        self.vectorizer.fit([
            "film güzel",
            "film kötü"
        ])

    def test_token_coverage(self):

        results = analyze_token_coverage(
            self.vectorizer,
            ["film güzel otel"]
        )

        self.assertEqual(
            results["Total Tokens"], 3
        )

        self.assertEqual(
            results["Known Tokens"], 2
        )

        self.assertEqual(
            results["OOV Tokens"], 1
        )

        self.assertAlmostEqual(
            results["Token Coverage (%)"],
            100 * 2 / 3
        )

    def test_zero_vector_detection(self):

        results = analyze_feature_coverage(
            self.vectorizer,
            [
                "film güzel",
                "otel personel"
            ]
        )

        self.assertEqual(
            results["Zero-vector Reviews"], 1
        )

        self.assertAlmostEqual(
            results["Zero-vector Rate (%)"],
            50.0
        )

    def test_coverage_preserves_vocabulary(self):

        original_vocab = (
            self.vectorizer.vocabulary_.copy()
        )

        evaluate_vocabulary_coverage(
            self.vectorizer,
            pd.Series(["otel personel"]),
            source_domain="Movie",
            target_domain="Hotel"
        )

        self.assertEqual(
            self.vectorizer.vocabulary_,
            original_vocab
        )

    def test_cross_domain_identification(self):

        results = evaluate_vocabulary_coverage(
            self.vectorizer,
            pd.Series(["film otel"]),
            source_domain="Movie",
            target_domain="Hotel"
        )

        self.assertEqual(
            results["Experiment Type"],
            "Cross-domain"
        )


if __name__ == "__main__":
    unittest.main()