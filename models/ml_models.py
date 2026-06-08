"""
Machine-learning models for blood glucose prediction using hand-crafted
time-series features (lag values, rolling stats, time-of-day).

Models:
  - XGBoost
  - LightGBM
  - Random Forest
  - Extra Trees

Feature set is compatible with utils.preprocessing.add_lag_features().
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional


# ---------------------------------------------------------------------------
# Feature matrix builder (2-D, for sklearn/XGB/LGBM)
# ---------------------------------------------------------------------------

def build_feature_matrix(
    norm: np.ndarray,
    lookback: int,
    horizon: int,
    target_col: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Flatten the lookback window into a 1-D feature vector per sample.

    Args:
        norm:       (T, F) normalised feature array
        lookback:   window size
        horizon:    steps ahead

    Returns:
        X: (N, lookback * F)
        y: (N,)
    """
    X, y = [], []
    for i in range(len(norm) - lookback - horizon + 1):
        window = norm[i : i + lookback].flatten()
        X.append(window)
        y.append(norm[i + lookback + horizon - 1, target_col])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ---------------------------------------------------------------------------
# Model builders (return fitted sklearn-compatible objects)
# ---------------------------------------------------------------------------

def build_xgboost(n_estimators: int = 400, max_depth: int = 6, lr: float = 0.05):
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=lr,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
    except ImportError:
        raise ImportError("Install xgboost: pip install xgboost")


def build_lightgbm(n_estimators: int = 400, max_depth: int = 6, lr: float = 0.05):
    try:
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=lr,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        raise ImportError("Install lightgbm: pip install lightgbm")


def build_random_forest(n_estimators: int = 300):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=42)


def build_extra_trees(n_estimators: int = 300):
    from sklearn.ensemble import ExtraTreesRegressor
    return ExtraTreesRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=42)
