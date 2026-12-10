"""Style-conditioned LSTM neural network architecture for symbolic music generation."""

from __future__ import annotations

import keras
from keras import layers

from src.config import (
    DEFAULT_EMBED_DIM,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LSTM_UNITS,
    DEFAULT_STYLE_EMBED_DIM,
)


def build_lstm_model(
    vocab_size: int,
    seq_length: int,
    num_styles: int,
    lstm_units: int = DEFAULT_LSTM_UNITS,
    embed_dim: int = DEFAULT_EMBED_DIM,
    style_embed_dim: int = DEFAULT_STYLE_EMBED_DIM,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> keras.Model:
    """Build and compile a style-conditioned two-layer LSTM model."""
    seq_input = keras.Input(shape=(seq_length,), dtype="int32", name="note_sequence")
    style_input = keras.Input(shape=(1,), dtype="int32", name="style_id")

    token_emb = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embed_dim,
        name="token_embedding",
    )(seq_input)

    style_emb = layers.Embedding(
        input_dim=max(1, num_styles),
        output_dim=style_embed_dim,
        name="style_embedding",
    )(style_input)
    style_vec = layers.Flatten()(style_emb)
    style_seq = layers.RepeatVector(seq_length)(style_vec)

    merged = layers.Concatenate(axis=-1, name="sequence_style_concat")([token_emb, style_seq])
    x = layers.SpatialDropout1D(0.15)(merged)
    x = layers.LSTM(lstm_units, return_sequences=True, name="lstm_layer_1")(x)
    x = layers.Dropout(0.25)(x)
    x = layers.LSTM(lstm_units, name="lstm_layer_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(lstm_units, activation="relu", name="dense_projection")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(vocab_size, activation="softmax", name="next_token_probs")(x)

    model = keras.Model(inputs=[seq_input, style_input], outputs=outputs, name="AI_Music_Studio_LSTM")
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

