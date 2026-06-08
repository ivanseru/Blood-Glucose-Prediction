"""
Temporal Convolutional Network (TCN) for blood glucose prediction.

Uses stacked dilated causal Conv1D residual blocks:
    dilation rates = [1, 2, 4, 8, 16, 32] → receptive field = 64 steps

Reference:
    Bai et al. "An Empirical Evaluation of Generic Convolutional and
    Recurrent Networks for Sequence Modeling", 2018.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class ResidualBlock(layers.Layer):
    def __init__(self, filters: int, kernel_size: int, dilation: int, dropout: float = 0.2, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = layers.Conv1D(
            filters, kernel_size,
            dilation_rate=dilation,
            padding="causal",
            activation="relu",
        )
        self.conv2 = layers.Conv1D(
            filters, kernel_size,
            dilation_rate=dilation,
            padding="causal",
            activation="relu",
        )
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)
        self.proj = layers.Conv1D(filters, 1, padding="same")  # residual projection
        self.add = layers.Add()
        self.relu = layers.Activation("relu")

    def call(self, x, training=False):
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.drop1(h, training=training)
        h = self.conv2(h)
        h = self.norm2(h)
        h = self.drop2(h, training=training)
        res = self.proj(x)
        return self.relu(self.add([h, res]))


class TCN(keras.Model):
    """Full TCN model with stacked residual dilated convolutions."""

    def __init__(
        self,
        n_features: int,
        filters: int = 64,
        kernel_size: int = 3,
        n_layers: int = 6,
        dropout: float = 0.2,
        name: str = "TCN",
    ):
        super().__init__(name=name)
        self.blocks = [
            ResidualBlock(
                filters, kernel_size,
                dilation=2 ** i,
                dropout=dropout,
                name=f"res_block_{i}",
            )
            for i in range(n_layers)
        ]
        self.slice_last = layers.Lambda(lambda x: x[:, -1, :])
        self.fc = layers.Dense(32, activation="relu")
        self.out = layers.Dense(1)

    def call(self, x, training=False):
        h = x
        for block in self.blocks:
            h = block(h, training=training)
        h = self.slice_last(h)
        h = self.fc(h)
        return self.out(h)


def build_tcn(
    lookback: int,
    n_features: int,
    filters: int = 64,
    kernel_size: int = 3,
    n_layers: int = 6,
    dropout: float = 0.2,
    lr: float = 1e-3,
) -> keras.Model:
    model = TCN(n_features, filters, kernel_size, n_layers, dropout)
    import tensorflow as tf
    model(tf.zeros((1, lookback, n_features)))
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return model
