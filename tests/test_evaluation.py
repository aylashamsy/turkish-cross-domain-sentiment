import unittest

from src.evaluation import calculate_metrics, sentiment_confusion_matrix, sentiment_report


class EvaluationTests(unittest.TestCase):
    def test_positive_class_and_macro_metrics(self):
        actual, predicted = [0, 0, 0, 1], [0, 0, 1, 1]
        metrics = calculate_metrics(actual, predicted)
        self.assertEqual(metrics["Accuracy"], .75)
        self.assertEqual(metrics["Precision"], .5)
        self.assertEqual(metrics["Recall"], 1.0)
        self.assertAlmostEqual(metrics["F1-score"], 2 / 3)
        self.assertAlmostEqual(metrics["Macro Precision"], .75)
        self.assertAlmostEqual(metrics["Macro Recall"], 5 / 6)
        self.assertAlmostEqual(metrics["Macro F1"], 11 / 15)
        self.assertEqual(sentiment_confusion_matrix(actual, predicted).tolist(), [[2, 1], [0, 1]])
        self.assertIn("Positive", sentiment_report(actual, predicted))

    def test_zero_division(self):
        metrics = calculate_metrics([0, 1], [0, 0])
        self.assertEqual(metrics["Precision"], 0)
        self.assertEqual(metrics["F1-score"], 0)
