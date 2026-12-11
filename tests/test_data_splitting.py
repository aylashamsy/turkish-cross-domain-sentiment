import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd

from src.config import CONFIG_DIR
from src.data_loader import load_config, load_partition
from src.data_splitting import (
    encode_labels,
    export_partitions,
    split_domain_dataset,
    validate_partition_overlap,
    validate_saved_partitions,
)


class DataSplittingTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(CONFIG_DIR / "preprocessing_config.json")
        labels = pd.Series(["Negative", "Positive"] * 50)
        self.frame = pd.DataFrame({
            "ReviewId": range(100),
            "Type": "Movie Review",
            "Class": labels,
            "Split": "train",
            "Fold": 0,
            "cleaned_content": [f"review {i}" for i in range(100)],
            "label": encode_labels(labels, self.config["label_mapping"]),
        })

    def split(self):
        return split_domain_dataset(
            self.frame, split=self.config["split"],
            random_state=self.config["random_state"],
        )

    def test_label_encoding(self):
        self.assertEqual(self.frame["label"].tolist(), [0, 1] * 50)

    def test_deterministic_stratified_split(self):
        partitions = self.split()
        self.assertEqual([len(frame) for frame in partitions], [80, 10, 10])
        self.assertEqual([frame["label"].mean() for frame in partitions], [.5, .5, .5])
        for first, second in zip(partitions, self.split()):
            pd.testing.assert_frame_equal(first, second)
        names = ("train", "validation", "test")
        self.assertEqual(len(validate_partition_overlap(dict(zip(names, partitions)))), 3)
        with self.assertRaises(ValueError):
            validate_partition_overlap({"train": partitions[0], "other": partitions[0]})

    def test_export_preserves_rows_and_rejects_overwrite(self):
        partitions = {"movie_train": self.split()[0]}
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            export_partitions(partitions, directory)
            loaded = {"movie_train": load_partition(directory / "movie_train.csv")}
            self.assertTrue(validate_saved_partitions(partitions, loaded)["Passed"].all())
            with self.assertRaises(FileExistsError):
                export_partitions(partitions, directory)
