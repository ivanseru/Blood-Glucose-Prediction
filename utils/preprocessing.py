"""
Data preprocessing utilities for blood glucose prediction.
Supports the original BG_Sample*.csv / BG_sample*.xlsx format
as well as synthetic data generation for reproducible experiments.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Tuple, Optional, List


# ---------------------------------------------------------------------------
# Synthetic CGM data generator (mirrors real Dexcom G5 statistics)
# ---------------------------------------------------------------------------

def generate_synthetic_cgm(
    n_patients: int = 5,
    days: int = 7,
    interval_min: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic synthetic CGM data for reproducible experiments.

    Returns a DataFrame with columns:
        patient_id, Timestamp, Glucose, Insulin, Meal
    """
    rng = np.random.default_rng(seed)
    records = []
    readings_per_day = (24 * 60) // interval_min

    for pid in range(n_patients):
        baseline = rng.uniform(100, 140)
        t = pd.Timestamp("2021-01-01")
        g = baseline

        for _ in range(days * readings_per_day):
            # Random walk with mean-reversion
            g += rng.normal(0, 2) - 0.05 * (g - baseline)
            g = np.clip(g, 60, 400)

            # Sparse insulin events (once every ~4 h)
            insulin = 1.0 if rng.random() < 0.02 else 0.0
            if insulin:
                g = max(60, g - rng.uniform(10, 30))

            # Sparse meal events (3 meals / day on average)
            meal = rng.uniform(20, 80) if rng.random() < 0.021 else 0.0
            if meal > 0:
                g = min(400, g + rng.uniform(20, 60))

            records.append(
                {
                    "patient_id": pid,
                    "Timestamp": t,
                    "Glucose": round(g, 1),
                    "Insulin": insulin,
                    "Meal": meal,
                }
            )
            t += pd.Timedelta(minutes=interval_min)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Real-data loader (original project format)
# ---------------------------------------------------------------------------

def load_real_data(path: str) -> pd.DataFrame:
    """
    Load data in the original BG_Sample*.csv or BG_sample*.xlsx format.
    Returns a cleaned DataFrame with columns: Timestamp, Glucose, Insulin, Meal.
    """
    if path.endswith(".xlsx"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    drop_cols = [c for c in df.columns if c.lower() in
                 {"index", "unnamed: 0", "event subtype", "device info",
                  "transmitter id", "transmitter time", "duration",
                  "glucose rate of change", "source device id"}]
    df = df.drop(columns=drop_cols, errors="ignore")

    if "Event" in df.columns:
        df = df[df["Event"].str.upper() == "EGV"].copy()
        df = df.drop(columns=["Event"], errors="ignore")

    # Standardise glucose
    for col in df.columns:
        if "glucose" in col.lower():
            df[col] = df[col].replace({"높음": 400, "낮음": 60, "High": 400, "Low": 60})
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].clip(60, 400)

    df = df.dropna(subset=[c for c in df.columns if "glucose" in c.lower()])
    df.columns = [c.strip().title() for c in df.columns]

    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)

    for col in ["Insulin", "Meal"]:
        if col not in df.columns:
            df[col] = 0.0

    return df[["Timestamp", "Glucose", "Insulin", "Meal"]]


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cyclical time-of-day and day-of-week features."""
    df = df.copy()
    t = df["Timestamp"]
    minutes = t.dt.hour * 60 + t.dt.minute
    df["sin_tod"] = np.sin(2 * np.pi * minutes / 1440)
    df["cos_tod"] = np.cos(2 * np.pi * minutes / 1440)
    df["sin_dow"] = np.sin(2 * np.pi * t.dt.dayofweek / 7)
    df["cos_dow"] = np.cos(2 * np.pi * t.dt.dayofweek / 7)
    return df


def add_lag_features(df: pd.DataFrame, lags: List[int]) -> pd.DataFrame:
    """Rolling-lag features for gradient boosting models."""
    df = df.copy()
    for lag in lags:
        df[f"glucose_lag_{lag}"] = df["Glucose"].shift(lag)
    df["glucose_diff_1"] = df["Glucose"].diff(1)
    df["glucose_diff_2"] = df["Glucose"].diff(2)
    df["glucose_roll_mean_6"] = df["Glucose"].rolling(6).mean()
    df["glucose_roll_std_6"] = df["Glucose"].rolling(6).std()
    return df.dropna().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Sequence creation
# ---------------------------------------------------------------------------

def create_sequences(
    data: np.ndarray,
    lookback: int,
    horizon: int,
    target_col: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create (X, y) sliding-window sequences.

    Args:
        data:       (T, F) normalised feature array
        lookback:   number of past steps
        horizon:    steps ahead to predict (1 → next step)
        target_col: column index of the target (Glucose)

    Returns:
        X: (N, lookback, F)
        y: (N,)
    """
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback + horizon - 1, target_col])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

class DataPipeline:
    """
    End-to-end preprocessing pipeline:
        raw DataFrame → normalised sequences → inverse transform predictions.
    """

    def __init__(
        self,
        lookback: int = 6,
        horizons: List[int] = [3, 6, 12],
        features: Optional[List[str]] = None,
        scaler_type: str = "minmax",
    ):
        self.lookback = lookback
        self.horizons = horizons
        self.features = features or ["Glucose", "Insulin", "Meal"]
        self.scaler = MinMaxScaler() if scaler_type == "minmax" else StandardScaler()
        self.fitted = False

    def fit_transform(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit scaler and return normalised array (no sequences yet)."""
        arr = df[self.features].values.astype(np.float32)
        norm = self.scaler.fit_transform(arr)
        self.fitted = True
        return norm

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        arr = df[self.features].values.astype(np.float32)
        return self.scaler.transform(arr)

    def inverse_glucose(self, values: np.ndarray) -> np.ndarray:
        """Inverse-transform glucose predictions back to mg/dL."""
        dummy = np.zeros((len(values), len(self.features)), dtype=np.float32)
        dummy[:, 0] = values
        return self.scaler.inverse_transform(dummy)[:, 0]

    def make_sequences(
        self, norm: np.ndarray, horizon: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        return create_sequences(norm, self.lookback, horizon, target_col=0)

    def train_val_test_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        val_frac: float = 0.1,
        test_frac: float = 0.1,
    ):
        n = len(X)
        n_test = max(1, int(n * test_frac))
        n_val = max(1, int(n * val_frac))
        n_train = n - n_val - n_test
        return (
            X[:n_train], y[:n_train],
            X[n_train:n_train + n_val], y[n_train:n_train + n_val],
            X[n_train + n_val:], y[n_train + n_val:],
        )
