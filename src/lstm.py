"""Data preparation and training utilities for LSTM models."""

import numpy as np
import tensorflow as tf
from pathlib import Path
import time
from tensorflow.keras.layers import TextVectorization


def build_text_vectorizer(
    texts,
    *,
    max_vocab_size: int = 50000,
    max_sequence_length: int = 128
):
    """Learn a vocabulary from training texts only."""

    vectorizer = TextVectorization(
        max_tokens=max_vocab_size,
        standardize=None,
        split="whitespace",
        output_mode="int",
        output_sequence_length=max_sequence_length
    )

    text_dataset = tf.data.Dataset.from_tensor_slices(
        np.asarray(texts, dtype=str)
    ).batch(256)

    vectorizer.adapt(text_dataset)

    return vectorizer


def create_tf_dataset(
    texts,
    labels,
    *,
    batch_size: int = 64,
    shuffle: bool = False,
    seed: int = 42
):
    """Create batched TensorFlow datasets for LSTM experiments."""

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            np.asarray(texts, dtype=str),
            np.asarray(labels, dtype=np.float32)
        )
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(texts),
            seed=seed,
            reshuffle_each_iteration=True
        )

    dataset = (
        dataset
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    return dataset

def create_lstm_callbacks(
    checkpoint_path,
    *,
    patience: int = 3,
    history_path=None
):
    """Create callbacks for LSTM training."""

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            mode="min",
            verbose=1
        )
    ]

    if history_path is not None:
        history_path = Path(history_path)

        history_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        callbacks.append(
            tf.keras.callbacks.CSVLogger(
                filename=str(history_path),
                append=False
            )
        )

    return callbacks

def train_lstm_model(
    model,
    train_dataset,
    validation_dataset,
    *,
    epochs: int = 15,
    callbacks=None,
    verbose: int = 1
):
    """Train an LSTM model and return its history and duration."""

    start_time = time.perf_counter()

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=epochs,
        callbacks=callbacks,
        shuffle=False,
        verbose=verbose
    )

    training_time = time.perf_counter() - start_time

    return history, training_time