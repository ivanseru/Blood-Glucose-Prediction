"""
Attention-LSTM: stacked LSTM with a multi-head self-attention layer.

Architecture:
    Input → LSTM (return_sequences) → MultiHeadAttention → GlobalAvgPool → Dense → Output
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class AttentionLSTM(keras.Model):
    """LSTM encoder with multi-head attention over the time dimension."""

    def __init__(
        self,
        lookback: int,
        n_features: int,
        lstm_units: int = 128,
        num_heads: int = 4,
        ff_dim: int = 64,
        dropout: float = 0.1,
        name: str = "AttentionLSTM",
    ):
        super().__init__(name=name)
        self.lstm1 = layers.LSTM(lstm_units, return_sequences=True)
        self.lstm2 = layers.LSTM(lstm_units // 2, return_sequences=True)
        self.attn = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=lstm_units // num_heads
        )
        self.norm = layers.LayerNormalization()
        self.dropout = layers.Dropout(dropout)
        self.gap = layers.GlobalAveragePooling1D()
        self.fc1 = layers.Dense(ff_dim, activation="relu")
        self.out = layers.Dense(1)

    def call(self, x, training=False):
        h = self.lstm1(x, training=training)           # (B, T, lstm_units)
        h = self.lstm2(h, training=training)           # (B, T, lstm_units//2)
        attn_out = self.attn(h, h, training=training)  # (B, T, lstm_units//2)
        h = self.norm(h + attn_out)
        h = self.dropout(h, training=training)
        h = self.gap(h)                                # (B, lstm_units//2)
        h = self.fc1(h)
        return self.out(h)


def build_attention_lstm(
    lookback: int,
    n_features: int,
    lstm_units: int = 128,
    num_heads: int = 4,
    ff_dim: int = 64,
    dropout: float = 0.1,
    lr: float = 1e-3,
) -> keras.Model:
    model = AttentionLSTM(
        lookback, n_features,
        lstm_units=lstm_units,
        num_heads=num_heads,
        ff_dim=ff_dim,
        dropout=dropout,
    )
    # Build with dummy forward pass
    import numpy as np
    model(tf.zeros((1, lookback, n_features)))
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="mse",
    )
    return model
