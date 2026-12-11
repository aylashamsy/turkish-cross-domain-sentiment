"""Read-only quality checks and ordered filtering for HUMIR reviews."""

import pandas as pd

PLACEHOLDER_PATTERN = r"\[(?:email|url|user)\]"


def missing_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Count missing values by column."""
    return pd.DataFrame({
        "Missing Count": frame.isna().sum(),
        "Missing Percentage": frame.isna().mean() * 100,
    })


def empty_reviews(text: pd.Series) -> pd.Series:
    """Find populated strings containing only whitespace."""
    return text.notna() & text.str.strip().eq("")


def placeholder_only_reviews(text: pd.Series) -> pd.Series:
    """Find reviews containing only placeholders and recognized punctuation."""
    remainder = text.str.replace(PLACEHOLDER_PATTERN, "", regex=True)
    remainder = remainder.str.replace(r"""[\s.,!?;:()\[\]"'-]+""", "", regex=True)
    return text.str.contains(PLACEHOLDER_PATTERN, na=False) & remainder.eq("")


def duplicate_reviews(
    texts: pd.Series, *, keep: str | bool = "first"
) -> pd.Series:
    """Mark exact duplicates using the specified pandas retention rule."""
    return texts.duplicated(keep=keep)


def conflicting_texts(frame: pd.DataFrame, text_column: str) -> pd.Index:
    """Return texts associated with multiple distinct sentiment labels."""
    counts = frame.groupby(text_column)["Class"].nunique()
    return counts[counts > 1].index


def group_overlap(
    frame: pd.DataFrame, text_column: str, group: str, first: str, second: str
) -> set[str]:
    """Return exact texts shared by two values of a grouping column."""
    first_texts = set(frame.loc[frame[group] == first, text_column])
    second_texts = set(frame.loc[frame[group] == second, text_column])
    return first_texts & second_texts


def cross_domain_overlap(frame: pd.DataFrame, text_column: str) -> set[str]:
    """Return texts shared between the movie and hotel domains."""
    return group_overlap(frame, text_column, "Type", "Movie Review", "Hotel Review")


def train_test_overlap(frame: pd.DataFrame, text_column: str) -> set[str]:
    """Return exact texts shared by the original HUMIR train and test splits."""
    return group_overlap(frame, text_column, "Split", "train", "test")


def filter_reviews(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the original four filters and report removals for this run."""
    column = "cleaned_content"
    text = frame[column]
    valid = frame.loc[~(empty_reviews(text) | placeholder_only_reviews(text))]
    consistent = valid.loc[~valid[column].isin(conflicting_texts(valid, column))]
    separate = consistent.loc[
        ~consistent[column].isin(cross_domain_overlap(consistent, column))
    ]
    unique = (
        separate.sort_values("ReviewId")
        .drop_duplicates(subset=[column], keep="first")
        .reset_index(drop=True)
    )
    stages = (
        ("Empty and Placeholder-only Removal", len(frame), len(valid)),
        ("Conflicting Label Removal", len(valid), len(consistent)),
        ("Cross-Domain Overlap Removal", len(consistent), len(separate)),
        ("Duplicate Review Removal", len(separate), len(unique)),
    )
    removal_summary = pd.DataFrame([
        {
            "Operation": operation,
            "Before": before,
            "Removed": before - after,
            "After": after,
            "Removed Percentage": round((before - after) / before * 100, 4)
            if before else 0.0,
        }
        for operation, before, after in stages
    ])
    return unique, removal_summary


def validate_clean_reviews(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the final quality summary and reject any remaining defects."""
    column = "cleaned_content"
    text = frame[column]
    checks = {
        "Missing Cleaned Texts": text.isna().sum(),
        "Empty Reviews": empty_reviews(text).sum(),
        "Duplicated Texts": duplicate_reviews(text).sum(),
        "Conflicting Unique Texts": len(conflicting_texts(frame, column)),
        "Cross-Domain Overlap": len(cross_domain_overlap(frame, column)),
        "Duplicated Review IDs": frame["ReviewId"].duplicated().sum(),
    }
    if any(checks.values()) or placeholder_only_reviews(text).any():
        raise ValueError("Filtered reviews failed final quality validation")
    return pd.DataFrame(
        {"Metric": ["Total Reviews", *checks], "Value": [len(frame), *checks.values()]}
    )
