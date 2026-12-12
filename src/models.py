"""Neural network architectures for sentiment classification."""

import tensorflow as tf

from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dropout,
    Dense
)


def build_lstm_model(
    vectorizer,
    *,
    embedding_dim: int = 128,
    lstm_units: int = 64,
    dropout_rate: float = 0.3,
    model_name: str = "sentiment_lstm"
):
    """Build an end-to-end LSTM sentiment classification model."""

    model = Sequential(
        [
            Input(
                shape=(),
                dtype=tf.string,
                name="review_input"
            ),

            vectorizer,

            Embedding(
                input_dim=vectorizer.vocabulary_size(),
                output_dim=embedding_dim,
                mask_zero=True,
                name="embedding"
            ),

            LSTM(
                units=lstm_units,
                return_sequences=False,
                name="lstm"
            ),

            Dropout(
                rate=dropout_rate,
                name="dropout"
            ),

            Dense(
                units=1,
                activation="sigmoid",
                name="sentiment_output"
            )
        ],
        name=model_name
    )

    return model


def compile_lstm_model(
    model,
    *,
    learning_rate: float = 0.001
):
    """Configure the optimizer, loss, and evaluation metrics."""

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),

        loss=tf.keras.losses.BinaryCrossentropy(),

        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),

            tf.keras.metrics.Precision(
                name="precision"
            ),

            tf.keras.metrics.Recall(
                name="recall"
            ),

            tf.keras.metrics.AUC(
                name="auc"
            )
        ]
    )

    return model