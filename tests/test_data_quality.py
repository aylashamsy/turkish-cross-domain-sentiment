import unittest

import pandas as pd

from src.data_quality import (
    conflicting_texts,
    cross_domain_overlap,
    duplicate_reviews,
    filter_reviews,
    validate_clean_reviews,
)


class DataQualityTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            [
                (7, "Movie Review", "Positive", "duplicate"),
                (3, "Movie Review", "Positive", "duplicate"),
                (4, "Movie Review", "Positive", "conflict"),
                (5, "Hotel Review", "Negative", "conflict"),
                (6, "Movie Review", "Positive", "shared"),
                (1, "Hotel Review", "Positive", "shared"),
                (2, "Hotel Review", "Negative", "[url]!"),
                (8, "Hotel Review", "Negative", ""),
                (9, "Hotel Review", "Negative", "valid"),
            ],
            columns=["ReviewId", "Type", "Class", "cleaned_content"],
        )

    def test_duplicate_detection(self):
        self.assertEqual(duplicate_reviews(self.frame["cleaned_content"]).sum(), 3)

    def test_conflicts_and_cross_domain_overlap(self):
        self.assertEqual(set(conflicting_texts(self.frame, "cleaned_content")), {"conflict"})
        self.assertEqual(cross_domain_overlap(self.frame, "cleaned_content"), {"conflict", "shared"})

    def test_filter_rules_order_and_repeatability(self):
        filtered, log = filter_reviews(self.frame)
        self.assertEqual(filtered["ReviewId"].tolist(), [3, 9])
        self.assertEqual(log["Removed"].tolist(), [2, 2, 2, 1])
        pd.testing.assert_frame_equal(log, filter_reviews(self.frame)[1])
        validate_clean_reviews(filtered)
        self.assertEqual(len(self.frame), 9)
