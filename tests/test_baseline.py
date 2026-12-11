import unittest

import numpy as np
from scipy.sparse import issparse

from src.baseline import (
    analyze_sparse_matrix,
    create_logistic_model,
    create_vectorizer,
    fit_tfidf,
    transform_tfidf,
)
from src.config import CONFIG_DIR
from src.data_loader import load_config


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(CONFIG_DIR / "baseline_config.json")

    def test_vocabulary_uses_only_training(self):
        vectorizer = create_vectorizer(self.config)
        self.assertIs(vectorizer.tokenizer, str.split)
        self.assertIs(vectorizer.dtype, np.float64)
        train, _ = fit_tfidf(vectorizer, ["iyi film", "iyi film"])
        vocabulary = vectorizer.vocabulary_.copy()
        validation, _ = transform_tfidf(vectorizer, ["validationonly validationonly"])
        self.assertEqual(vectorizer.vocabulary_, vocabulary)
        self.assertEqual(set(vocabulary), {"iyi", "film", "iyi film"})
        self.assertTrue(issparse(train) and issparse(validation))
        self.assertEqual(validation.nnz, 0)

    def test_sparse_matrix_statistics(self):
        vectorizer = create_vectorizer(self.config)
        matrix, _ = fit_tfidf(vectorizer, ["iyi film", "iyi film"])
        stats = analyze_sparse_matrix(matrix)
        self.assertEqual(stats["Rows"], 2)
        self.assertEqual(stats["Features"], 3)
        self.assertEqual(stats["Non-zero Values"], 6)
        expected_bytes = sum(part.nbytes for part in (matrix.data, matrix.indices, matrix.indptr))
        self.assertEqual(stats["Sparse Memory (MiB)"], expected_bytes / 1024**2)

    def test_logistic_regression_configuration(self):
        model = create_logistic_model(self.config)
        self.assertEqual(
            (model.C, model.solver, model.max_iter, model.random_state),
            (1.0, "lbfgs", 1000, 42),
        )
