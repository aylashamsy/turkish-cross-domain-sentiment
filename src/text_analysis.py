"""Token counts, vocabulary overlap, and sequence-length analysis."""

import re
from collections import Counter
from collections.abc import Callable, Iterable

import pandas as pd

from .preprocessing import turkish_lowercase


def tokenize_for_eda(text: str) -> list[str]:
    """Extract alphabetic Turkish tokens for exploratory word plots."""
    return re.findall(r"[a-zçğıöşüâîû]+", turkish_lowercase(text))


def build_word_counter(
    texts: Iterable[str], tokenize: Callable[[str], list[str]] = str.split
) -> Counter[str]:
    """Count words using whitespace tokenization unless a tokenizer is supplied."""
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))
    return counter


def word_counts(texts: pd.Series) -> pd.Series:
    """Count whitespace-separated words per review."""
    return texts.str.split().str.len()


def review_lengths(texts: pd.Series) -> pd.DataFrame:
    """Return original character and whitespace-word counts per review."""
    return pd.DataFrame({
        "char_count": texts.str.len(), "word_count": word_counts(texts),
    })


def vocabulary_overlap(
    first: set[str], second: set[str]
) -> tuple[set[str], set[str], float]:
    """Return the intersection, union, and Jaccard similarity."""
    shared, union = first & second, first | second
    return shared, union, len(shared) / len(union) if union else 0.0


def vocabulary_coverage(
    counters: dict[str, Counter[str]], sizes: list[int], *, reserved: int = 2
) -> pd.DataFrame:
    """Measure source training token coverage after reserving special IDs."""
    rows = []
    for domain, counter in counters.items():
        total = sum(counter.values())
        for size in sizes:
            covered = sum(count for _, count in counter.most_common(size - reserved))
            coverage = covered / total * 100 if total else 0.0
            rows.append({
                "Domain": domain, "Vocabulary Size": size,
                "Coverage (%)": round(coverage, 2),
                "Uncovered (%)": round(100 - coverage, 2),
            })
    return pd.DataFrame(rows)


def sequence_length_statistics(lengths: dict[str, pd.Series]) -> pd.DataFrame:
    """Summarize source training lengths using the original percentiles."""
    return pd.DataFrame({
        domain: counts.describe(percentiles=[.50, .75, .90, .95, .99])
        for domain, counts in lengths.items()
    })


def truncation_coverage(
    lengths: dict[str, pd.Series], options: list[int], *, training: bool = False
) -> pd.DataFrame:
    """Report review coverage at each candidate sequence length."""
    rows = []
    for domain, counts in lengths.items():
        for limit in options:
            if training:
                coverage = counts.le(limit).mean() * 100
                row = {
                    "Coverage (%)": round(coverage, 2),
                    "Truncation (%)": round(100 - coverage, 2),
                }
            else:
                truncated = counts.gt(limit).sum()
                truncation = truncated / len(counts) * 100
                row = {
                    "Truncated Reviews": truncated, "Truncation (%)": truncation,
                    "Coverage (%)": 100 - truncation,
                }
            rows.append({"Domain": domain, "Max Length": limit, **row})
    return pd.DataFrame(rows)


def ngram_counts(features: Iterable[str]) -> pd.Series:
    """Count features by the number of tokens in each n-gram."""
    counts = pd.Series([len(feature.split()) for feature in features], dtype=int)
    counts = counts.value_counts().sort_index()
    counts.index = [f"{n}-gram" for n in counts.index]
    return counts
