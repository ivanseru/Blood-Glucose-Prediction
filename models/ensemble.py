"""
Ensemble methods for blood glucose prediction.

1. WeightedEnsemble       – Fixed or optimised convex combination of predictions.
2. StackingEnsemble       – Meta-learner (Ridge) trained on base-model OOF predictions.
3. BayesianWeightOptimiser – SciPy Nelder-Mead search over simplex of weights.
4. NeuralEnsemble         – Small MLP that learns to combine base predictions (trainable).

All accept raw numpy prediction arrays; no TF/PyTorch required.
"""

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. Weighted Ensemble
# ---------------------------------------------------------------------------

class WeightedEnsemble:
    """Convex combination: pred = Σ w_i * pred_i,  Σ w_i = 1, w_i ≥ 0."""

    def __init__(self, weights: Optional[np.ndarray] = None):
        self.weights = weights

    def fit(self, predictions: np.ndarray, y_true: np.ndarray):
        """
        Optimise weights by minimising MSE using Nelder-Mead on the simplex.

        Args:
            predictions: (N, M) array — N samples, M base models
            y_true:      (N,) ground truth
        """
        n_models = predictions.shape[1]
        w0 = np.ones(n_models) / n_models

        def loss(w):
            w = np.clip(w, 0, None)
            w /= w.sum() + 1e-12
            pred = predictions @ w
            return np.mean((pred - y_true) ** 2)

        result = minimize(loss, w0, method="Nelder-Mead",
                          options={"maxiter": 5000, "xatol": 1e-8})
        w = np.clip(result.x, 0, None)
        self.weights = w / (w.sum() + 1e-12)
        return self

    def predict(self, predictions: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Call fit() first or pass weights in constructor.")
        return predictions @ self.weights


# ---------------------------------------------------------------------------
# 2. Stacking Ensemble
# ---------------------------------------------------------------------------

class StackingEnsemble:
    """
    Two-layer stacking:
        Layer 1 – base model predictions (passed in as arrays)
        Layer 2 – Ridge meta-learner trained on OOF predictions
    """

    def __init__(self, alpha: float = 1.0, n_splits: int = 5):
        self.meta = Ridge(alpha=alpha, fit_intercept=True)
        self.n_splits = n_splits

    def fit(self, predictions: np.ndarray, y_true: np.ndarray):
        """
        Args:
            predictions: (N, M) base model predictions on the *training* set
            y_true:      (N,) ground truth
        """
        # Use KFold OOF so meta-learner doesn't see train predictions directly
        oof = np.zeros_like(predictions)
        kf = KFold(n_splits=self.n_splits, shuffle=False)
        for train_idx, val_idx in kf.split(predictions):
            meta_tmp = Ridge(alpha=self.meta.alpha)
            meta_tmp.fit(predictions[train_idx], y_true[train_idx])
            oof[val_idx] = meta_tmp.predict(predictions[val_idx]).reshape(-1, 1)
        self.meta.fit(oof, y_true)
        return self

    def predict(self, predictions: np.ndarray) -> np.ndarray:
        return self.meta.predict(predictions)


# ---------------------------------------------------------------------------
# 3. Bayesian Weight Optimiser (alias, more robust implementation)
# ---------------------------------------------------------------------------

class BayesianWeightOptimiser(WeightedEnsemble):
    """
    Same Nelder-Mead weight search as WeightedEnsemble but exposed separately
    for clarity and potential future extension to Bayesian optimisation.
    """
    pass


# ---------------------------------------------------------------------------
# 4. Neural Ensemble (trainable combiner)
# ---------------------------------------------------------------------------

class NeuralEnsemble:
    """
    Small MLP meta-learner that takes base predictions as input.
    Uses TensorFlow/Keras; falls back to WeightedEnsemble if unavailable.
    """

    def __init__(self, n_models: int, hidden: int = 16, epochs: int = 100, lr: float = 1e-3):
        self.n_models = n_models
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.model = None

    def _build(self):
        try:
            import tensorflow as tf
            from tensorflow import keras
            from tensorflow.keras import layers
            model = keras.Sequential(
                [
                    layers.Dense(self.hidden, activation="relu", input_shape=(self.n_models,)),
                    layers.Dense(self.hidden // 2, activation="relu"),
                    layers.Dense(1),
                ],
                name="NeuralEnsemble",
            )
            model.compile(optimizer=keras.optimizers.Adam(self.lr), loss="mse")
            return model
        except ImportError:
            return None

    def fit(self, predictions: np.ndarray, y_true: np.ndarray):
        self.model = self._build()
        if self.model is None:
            self._fallback = WeightedEnsemble().fit(predictions, y_true)
            return self
        self.model.fit(
            predictions, y_true,
            epochs=self.epochs,
            batch_size=32,
            verbose=0,
        )
        return self

    def predict(self, predictions: np.ndarray) -> np.ndarray:
        if self.model is None:
            return self._fallback.predict(predictions)
        return self.model.predict(predictions, verbose=0).flatten()


# ---------------------------------------------------------------------------
# Utility: collect predictions from a list of fitted models
# ---------------------------------------------------------------------------

def collect_predictions(
    models: List,
    X: np.ndarray,
    model_names: Optional[List[str]] = None,
    is_keras: Optional[List[bool]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Run inference for each model and stack into (N, M) array.

    Args:
        models:      list of fitted model objects
        X:           input array (N, lookback, F) for Keras or (N, features) for sklearn
        model_names: optional list of names
        is_keras:    list of booleans; True → model.predict(X, verbose=0).flatten()
    """
    if model_names is None:
        model_names = [f"model_{i}" for i in range(len(models))]
    if is_keras is None:
        is_keras = [True] * len(models)

    preds = []
    for m, keras_flag in zip(models, is_keras):
        if keras_flag:
            p = m.predict(X, verbose=0).flatten()
        else:
            p = m.predict(X).flatten()
        preds.append(p)

    return np.column_stack(preds), model_names
