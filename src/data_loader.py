"""Loading and validation for HUMIR datasets and experiment settings."""

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

BASELINE_COLUMNS = ("ReviewId", "cleaned_content", "label", "experiment_split")
RAW_COLUMNS = ("ReviewId", "Type", "Class", "Split", "Fold", "Content")
EXPECTED_SIZES = {
    "movie_train": 42576,
    "movie_validation": 5322,
    "movie_test": 5323,
    "hotel_train": 8929,
    "hotel_validation": 1116,
    "hotel_test": 1117,
}


def load_config(path: Path) -> dict:
    """Read a UTF-8 JSON experiment configuration."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def validate_schema(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    """Require all columns used by the experiment."""
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")


def load_raw_dataset(path: Path) -> pd.DataFrame:
    """Read the local raw CSV using the original missing-value handling."""
    frame = pd.read_csv(path, encoding="utf-8")
    validate_schema(frame, RAW_COLUMNS)
    return frame


def load_partition(path: Path, *, baseline_only: bool = False) -> pd.DataFrame:
    """Read one saved partition without interpreting literal text as missing."""
    frame = pd.read_csv(
        path,
        encoding="utf-8",
        keep_default_na=False,
        usecols=BASELINE_COLUMNS if baseline_only else None,
        dtype={"label": "int8"} if baseline_only else None,
    )
    validate_schema(frame, BASELINE_COLUMNS)
    return frame


def validate_partition(
    frame: pd.DataFrame, *, size: int, split: str
) -> None:
    """Check partition size, IDs, binary labels, text, and split markers."""
    validate_schema(frame, BASELINE_COLUMNS)
    if len(frame) != size:
        raise ValueError(f"Expected {size} rows, found {len(frame)}")
    if frame["ReviewId"].isna().any() or not frame["ReviewId"].is_unique:
        raise ValueError("Expected unique, populated review IDs")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Expected binary labels")
    texts = frame["cleaned_content"]
    if texts.isna().any() or texts.str.strip().eq("").any():
        raise ValueError("Found missing or blank review text")
    if not frame["experiment_split"].eq(split).all():
        raise ValueError(f"Expected split marker {split!r}")


def memory_mib(frame: pd.DataFrame) -> float:
    """Measure DataFrame memory including object contents."""
    return frame.memory_usage(deep=True).sum() / 1024**2


def separate_features(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return review texts and labels in their existing row order."""
    return frame["cleaned_content"], frame["label"]
