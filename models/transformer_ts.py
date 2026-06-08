"""
Time-Series Transformer for blood glucose prediction.

Architecture (encoder-only):
    Input → Positional Encoding → N × TransformerBlock → CLS token → Dense → Output

TransformerBlock = MultiHeadAttention + FFN with residuals and LayerNorm.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ---------------------------------------------------------------------------
# Positional encoding
# ---------------------------------------------------------------------------

def positional_encoding(max_len: int, d_model: int) -> tf.Tensor:
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""
    positions = np.arange(max_len)[:, np.newaxis]
    dims = np.arange(d_model)[np.newaxis, :]
    angles = positions / np.power(10000, (2 * (dims // 2)) / d_model)
    angles[:, 0::2] = np.sin(angles[:, 0::2])
    angles[:, 1::2] = np.cos(angles[:, 1::2])
    return tf.cast(angles[np.newaxis, :, :], dtype=tf.float32)  # (1, max_len, d_model)


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------

class TransformerBlock(layers.Layer):
    def __init__(self, d_model: int, num_heads: int, ff_dim: int, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
        self.ffn = keras.Sequential(
            [
                layers.Dense(ff_dim, activation="gelu"),
                layers.Dense(d_model),
            ]
        )
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x, training=False):
        attn_out = self.attn(x, x, training=training)
        attn_out = self.drop1(attn_out, training=training)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        ffn_out = self.drop2(ffn_out, training=training)
        return self.norm2(x + ffn_out)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class TimeSeriesTransformer(keras.Model):
    def __init__(
        self,
        lookback: int,
        n_features: int,
        d_model: int = 64,
        num_heads: int = 4,
        ff_dim: int = 128,
        n_layers: int = 3,
        dropout: float = 0.1,
        name: str = "Transformer",
    ):
        super().__init__(name=name)
        self.input_proj = layers.Dense(d_model)
        self.pos_enc = positional_encoding(lookback, d_model)
        self.blocks = [
            TransformerBlock(d_model, num_heads, ff_dim, dropout, name=f"tb_{i}")
            for i in range(n_layers)
        ]
        self.gap = layers.GlobalAveragePooling1D()
        self.fc = layers.Dense(32, activation="relu")
        self.drop = layers.Dropout(dropout)
        self.out = layers.Dense(1)

    def call(self, x, training=False):
        h = self.input_proj(x)             # (B, T, d_model)
        h = h + self.pos_enc               # add positional encoding
        for block in self.blocks:
            h = block(h, training=training)
        h = self.gap(h)                    # (B, d_model)
        h = self.drop(h, training=training)
        h = self.fc(h)
        return self.out(h)


def build_transformer(
    lookback: int,
    n_features: int,
    d_model: int = 64,
    num_heads: int = 4,
    ff_dim: int = 128,
    n_layers: int = 3,
    dropout: float = 0.1,
    lr: float = 1e-3,
) -> keras.Model:
    model = TimeSeriesTransformer(
        lookback, n_features, d_model, num_heads, ff_dim, n_layers, dropout
    )
    model(tf.zeros((1, lookback, n_features)))
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return model
