"""
PatchTST – Patch-based Time Series Transformer for BG prediction.

Key idea: split the time series into non-overlapping patches, project each
patch to a token embedding, then apply a standard Transformer encoder.
This drastically reduces the sequence length seen by attention.

Reference:
    Nie et al. "A Time Series is Worth 64 Words: Long-term Forecasting
    with Transformers", ICLR 2023.
"""

import math
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class PatchEmbedding(layers.Layer):
    """Split time series into patches and project to d_model."""

    def __init__(self, patch_len: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.patch_len = patch_len
        self.proj = layers.Dense(d_model)

    def call(self, x):
        # x: (B, T, F)
        B = tf.shape(x)[0]
        T = x.shape[1]
        F = x.shape[2]
        n_patches = T // self.patch_len
        # Trim to exact multiple
        x = x[:, : n_patches * self.patch_len, :]
        # Reshape to (B, n_patches, patch_len * F)
        x = tf.reshape(x, (B, n_patches, self.patch_len * F))
        return self.proj(x)  # (B, n_patches, d_model)


class PatchTST(keras.Model):
    """PatchTST encoder-only model."""

    def __init__(
        self,
        lookback: int,
        n_features: int,
        patch_len: int = 2,
        d_model: int = 64,
        num_heads: int = 4,
        ff_dim: int = 128,
        n_layers: int = 3,
        dropout: float = 0.1,
        name: str = "PatchTST",
    ):
        super().__init__(name=name)
        self.patch_embed = PatchEmbedding(patch_len, d_model)

        n_patches = lookback // patch_len
        pos = np.arange(n_patches)[np.newaxis, :, np.newaxis]
        dims = np.arange(d_model)[np.newaxis, np.newaxis, :]
        angles = pos / np.power(10000, (2 * (dims // 2)) / d_model)
        angles[..., 0::2] = np.sin(angles[..., 0::2])
        angles[..., 1::2] = np.cos(angles[..., 1::2])
        self.pos_enc = tf.cast(angles, tf.float32)

        self.blocks = []
        for i in range(n_layers):
            attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
            ffn = keras.Sequential([layers.Dense(ff_dim, activation="gelu"), layers.Dense(d_model)])
            self.blocks.append((attn, ffn,
                                 layers.LayerNormalization(epsilon=1e-6),
                                 layers.LayerNormalization(epsilon=1e-6),
                                 layers.Dropout(dropout),
                                 layers.Dropout(dropout)))

        self.gap = layers.GlobalAveragePooling1D()
        self.fc = layers.Dense(32, activation="relu")
        self.drop = layers.Dropout(dropout)
        self.out = layers.Dense(1)

    def call(self, x, training=False):
        h = self.patch_embed(x) + self.pos_enc   # (B, n_patches, d_model)
        for attn, ffn, n1, n2, d1, d2 in self.blocks:
            a = attn(h, h, training=training)
            h = n1(h + d1(a, training=training))
            f = ffn(h)
            h = n2(h + d2(f, training=training))
        h = self.gap(h)
        h = self.drop(h, training=training)
        h = self.fc(h)
        return self.out(h)


def build_patchtst(
    lookback: int,
    n_features: int,
    patch_len: int = 2,
    d_model: int = 64,
    num_heads: int = 4,
    ff_dim: int = 128,
    n_layers: int = 3,
    dropout: float = 0.1,
    lr: float = 1e-3,
) -> keras.Model:
    # Ensure lookback is divisible by patch_len
    if lookback % patch_len != 0:
        patch_len = 1
    model = PatchTST(lookback, n_features, patch_len, d_model, num_heads, ff_dim, n_layers, dropout)
    model(tf.zeros((1, lookback, n_features)))
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return model
