"""
Baseline recurrent models matching the original project:
  VanillaRNN, LSTM, StackedLSTM, BiLSTM, GRU
All return compiled tf.keras.Model instances.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def vanilla_rnn(lookback: int, n_features: int, units: int = 64) -> keras.Model:
    model = keras.Sequential(
        [
            layers.SimpleRNN(units, input_shape=(lookback, n_features)),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ],
        name="VanillaRNN",
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def lstm_model(lookback: int, n_features: int, units: int = 64) -> keras.Model:
    model = keras.Sequential(
        [
            layers.LSTM(units, input_shape=(lookback, n_features)),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ],
        name="LSTM",
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def stacked_lstm(lookback: int, n_features: int, units: int = 64) -> keras.Model:
    model = keras.Sequential(
        [
            layers.LSTM(units, return_sequences=True, input_shape=(lookback, n_features)),
            layers.LSTM(units // 2),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ],
        name="StackedLSTM",
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def bilstm(lookback: int, n_features: int, units: int = 64) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Bidirectional(
                layers.LSTM(units), input_shape=(lookback, n_features)
            ),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ],
        name="BiLSTM",
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def gru_model(lookback: int, n_features: int, units: int = 64) -> keras.Model:
    model = keras.Sequential(
        [
            layers.GRU(units, input_shape=(lookback, n_features)),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ],
        name="GRU",
    )
    model.compile(optimizer="adam", loss="mse")
    return model
