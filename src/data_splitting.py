"""Label encoding, stratified partitions, and CSV round-trip validation."""

from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .data_loader import validate_schema

EXPORT_COLUMNS = [
    "ReviewId", "Type", "Class", "Split", "Fold",
    "cleaned_content", "label", "experiment_split",
]


def encode_labels(labels: pd.Series, mapping: dict[str, int]) -> pd.Series:
    """Encode sentiment labels using the configured mapping."""
    return labels.map(mapping).astype(int)


def select_domain(frame: pd.DataFrame, domain: str) -> pd.DataFrame:
    """Select a domain in input order and reset its index."""
    return frame.loc[frame["Type"] == domain].reset_index(drop=True)


def split_domain_dataset(
    frame: pd.DataFrame, *, split: dict[str, float], random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratify training first, then stratify the held-out portion."""
    held_out = split["validation"] + split["test"]
    train, temporary = train_test_split(
        frame, test_size=held_out, stratify=frame["label"],
        random_state=random_state,
    )
    validation, test = train_test_split(
        temporary, test_size=split["test"] / held_out,
        stratify=temporary["label"], random_state=random_state,
    )
    train["experiment_split"] = "train"
    validation["experiment_split"] = "validation"
    test["experiment_split"] = "test"
    return train, validation, test


def summarize_partitions(partitions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize partition sizes and sentiment balance."""
    return pd.DataFrame([
        {
            "Partition": name,
            "Total": len(partition),
            "Negative": partition["label"].eq(0).sum(),
            "Positive": partition["label"].eq(1).sum(),
            "Negative (%)": round(partition["label"].eq(0).mean() * 100, 2),
            "Positive (%)": round(partition["label"].eq(1).mean() * 100, 2),
        }
        for name, partition in partitions.items()
    ])


def validate_partition_overlap(
    partitions: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Report and reject text or ID overlap across any pair of partitions."""
    keys = {
        name: (set(frame["cleaned_content"]), set(frame["ReviewId"]))
        for name, frame in partitions.items()
    }
    report = pd.DataFrame([
        {
            "Partition A": a, "Partition B": b,
            "Text Overlap": len(keys[a][0] & keys[b][0]),
            "ID Overlap": len(keys[a][1] & keys[b][1]),
        }
        for a, b in combinations(keys, 2)
    ], columns=["Partition A", "Partition B", "Text Overlap", "ID Overlap"])
    if report[["Text Overlap", "ID Overlap"]].ne(0).any().any():
        raise ValueError("Partitions contain overlapping review texts or IDs")
    return report


def export_partitions(
    partitions: dict[str, pd.DataFrame], directory: Path
) -> None:
    """Write new partitions in order without replacing existing files."""
    paths = {name: directory / f"{name}.csv" for name in partitions}
    for name, path in paths.items():
        if path.exists():
            raise FileExistsError(path)
        validate_schema(partitions[name], EXPORT_COLUMNS)
    directory.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for name, frame in partitions.items():
            path = paths[name]
            with path.open("x", encoding="utf-8", newline="") as file:
                created.append(path)
                frame.to_csv(file, columns=EXPORT_COLUMNS, index=False)
    except BaseException:
        for path in created:
            path.unlink()
        raise


def validate_saved_partitions(
    original: dict[str, pd.DataFrame], loaded: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Check saved sizes, IDs, labels and texts in their original row order."""
    rows = []
    for name, frame in original.items():
        observed = loaded[name]
        expected = frame.reset_index(drop=True)
        checks = {
            "Correct Size": len(expected) == len(observed),
            "Correct IDs": observed["ReviewId"].equals(expected["ReviewId"]),
            "Correct Labels": observed["label"].equals(expected["label"]),
            "Correct Texts": observed["cleaned_content"].equals(
                expected["cleaned_content"]
            ),
        }
        rows.append({
            "Dataset": name, "Rows": len(observed), **checks,
            "Passed": all(checks.values()),
        })
    report = pd.DataFrame(rows)
    if not report["Passed"].all():
        failed = report.loc[~report["Passed"], "Dataset"].tolist()
        raise ValueError(f"Saved partitions differ from the expected rows: {failed}")
    return report
