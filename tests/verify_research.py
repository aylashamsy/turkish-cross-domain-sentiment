"""Read-only reproduction checks for the existing local research data."""

from pathlib import Path
import sys
from hashlib import sha256

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline import (  # noqa: E402
    analyze_sparse_matrix,
    create_logistic_model,
    create_vectorizer,
    fit_model,
    fit_tfidf,
    predict,
    transform_tfidf,
)
from src.config import CONFIG_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR  # noqa: E402
from src.data_loader import (  # noqa: E402
    EXPECTED_SIZES,
    load_config,
    load_partition,
    load_raw_dataset,
    separate_features,
    validate_partition,
)
from src.data_quality import filter_reviews, validate_clean_reviews  # noqa: E402
from src.data_splitting import (  # noqa: E402
    EXPORT_COLUMNS,
    encode_labels,
    select_domain,
    split_domain_dataset,
    validate_partition_overlap,
    validate_saved_partitions,
)
from src.evaluation import calculate_metrics, sentiment_confusion_matrix  # noqa: E402
from src.preprocessing import clean_text  # noqa: E402
from src.text_analysis import ngram_counts  # noqa: E402


def verify_partitions() -> None:
    """Reproduce expected filtering and partition rows entirely in memory."""
    config = load_config(CONFIG_DIR / "preprocessing_config.json")
    raw = load_raw_dataset(RAW_DATA_DIR / "humir_sentiment.csv")
    assert raw["Type"].value_counts().to_dict() == {
        "Movie Review": 53400, "Hotel Review": 11600,
    }
    raw["cleaned_content"] = raw["Content"].map(clean_text)
    filtered, removals = filter_reviews(raw)
    assert removals["Removed"].tolist() == [0, 27, 15, 575]
    assert filtered["Type"].value_counts().to_dict() == {
        "Movie Review": 53221, "Hotel Review": 11162,
    }
    validate_clean_reviews(filtered)
    print(removals.to_string(index=False))
    filtered["label"] = encode_labels(filtered["Class"], config["label_mapping"])
    expected, saved = {}, {}
    for domain in ("movie", "hotel"):
        frames = split_domain_dataset(
            select_domain(filtered, f"{domain.title()} Review"),
            split=config["split"], random_state=config["random_state"],
        )
        for split, frame in zip(("train", "validation", "test"), frames):
            name = f"{domain}_{split}"
            expected[name] = frame
            path = PROCESSED_DATA_DIR / f"{name}.csv"
            saved[name] = load_partition(path)
            validate_partition(saved[name], size=EXPECTED_SIZES[name], split=split)
            print(f"{name}: {len(saved[name])} rows, SHA-256 {sha256(path.read_bytes()).hexdigest()}")
    validate_saved_partitions(expected, saved)
    for name, frame in expected.items():
        ordered = frame.reset_index(drop=True)
        for column in EXPORT_COLUMNS:
            assert saved[name][column].equals(ordered[column]), f"{name}: {column}"
    overlap = validate_partition_overlap(saved)
    print(f"All partition rows match in order. No text or ID overlap in {len(overlap)} pairs.")


def verify_movie_baseline() -> None:
    """Reproduce Movie validation and compare with the Day 4 reference."""
    config = load_config(CONFIG_DIR / "baseline_config.json")
    train = load_partition(PROCESSED_DATA_DIR / "movie_train.csv", baseline_only=True)
    validation = load_partition(
        PROCESSED_DATA_DIR / "movie_validation.csv", baseline_only=True,
    )
    train_texts, train_labels = separate_features(train)
    val_texts, val_labels = separate_features(validation)
    vectorizer = create_vectorizer(config)
    model = create_logistic_model(config)

    with threadpool_limits(limits=1):
        matrix, _ = fit_tfidf(vectorizer, train_texts)
        fit_model(model, matrix, train_labels)
        val_matrix, _ = transform_tfidf(vectorizer, val_texts)
        predictions, _ = predict(model, val_matrix)

    stats = analyze_sparse_matrix(matrix)
    grams = ngram_counts(vectorizer.get_feature_names_out()).to_dict()
    metrics = calculate_metrics(val_labels, predictions)
    confusion = sentiment_confusion_matrix(val_labels, predictions)
    print(f"TF-IDF: {matrix.shape}, {val_matrix.shape}, {matrix.nnz} nonzero, {grams}")
    print(f"Sparse training memory: {stats['Sparse Memory (MiB)']:.4f} MiB")
    print(f"Model: {model.coef_.shape}, {model.n_iter_[0]} iterations, {model.intercept_[0]:.10f} intercept")
    print(metrics)
    print(confusion)

    assert matrix.shape == (42576, 50000)
    assert val_matrix.shape == (5322, 50000)
    assert matrix.nnz == 1464807
    assert grams == {"1-gram": 23809, "2-gram": 26191}
    np.testing.assert_allclose(stats["Sparse Memory (MiB)"], 16.93, atol=.01)
    assert model.coef_.shape == (1, 50000)
    np.testing.assert_array_equal(model.n_iter_, [17])
    np.testing.assert_allclose(model.intercept_, [.05326775], atol=1e-6)
    reference = {
        "Accuracy": .8966553927095077,
        "Precision": .9038682497127537,
        "Recall": .8875517111696126,
        "F1-score": .8956356736242884,
        "Macro F1": .8966455256844925,
    }
    np.testing.assert_allclose(
        [metrics[name] for name in reference], list(reference.values()),
        rtol=0, atol=1e-12,
    )
    np.testing.assert_array_equal(confusion, [[2412, 251], [299, 2360]])


if __name__ == "__main__":
    verify_partitions()
    verify_movie_baseline()
