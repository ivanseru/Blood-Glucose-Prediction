"""
Evaluation metrics for blood glucose prediction:
  - RMSE, MAE, MARD (mean absolute relative difference)
  - Clarke Error Grid Analysis (zones A–E)
  - Summary table builder
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Scalar metrics
# ---------------------------------------------------------------------------

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def mard(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Relative Difference (%)."""
    return float(np.mean(np.abs(y_true - y_pred) / (y_true + 1e-8)) * 100)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {"RMSE": rmse(y_true, y_pred), "MAE": mae(y_true, y_pred), "MARD": mard(y_true, y_pred)}


# ---------------------------------------------------------------------------
# Clarke Error Grid Analysis
# ---------------------------------------------------------------------------

def clarke_ega(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Classify each point into Clarke EGA zones A–E.
    Returns percentage in each zone.

    Reference:
        Clarke et al., Diabetes Care 10(5):622-8, 1987.
    """
    zones = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}

    for ref, pred in zip(y_true, y_pred):
        zone = _classify_clarke(ref, pred)
        zones[zone] += 1

    total = len(y_true)
    return {k: round(v / total * 100, 2) for k, v in zones.items()}


def _classify_clarke(ref: float, pred: float) -> str:
    """Return Clarke EGA zone for a single (reference, prediction) pair."""
    # Zone A: within 20 % of reference OR both in hypoglycaemia range
    if (abs(pred - ref) / max(ref, 1) <= 0.20) or (ref < 70 and pred < 70):
        return "A"

    # Zone E: erroneous treatment required
    if (ref >= 180 and pred <= 70) or (ref <= 70 and pred >= 180):
        return "E"

    # Zone D: dangerous failure to detect hypo/hyperglycaemia
    if (ref >= 240 and 70 <= pred <= 180) or (ref <= 70 and 70 < pred <= 180):
        return "D"

    # Zone C
    if (ref > 70 and pred > ref * 1.30) or (ref >= 70 and ref <= 290 and pred < ref * 0.70):
        return "C"

    # Zone B: all remaining
    return "B"


# ---------------------------------------------------------------------------
# Summary builders
# ---------------------------------------------------------------------------

def build_summary_table(
    results: Dict[str, Dict[str, float]],
    horizon_label: str = "15 min",
) -> pd.DataFrame:
    """
    Build a comparison DataFrame from a dict of {model_name: metrics_dict}.
    """
    rows = []
    for model, metrics in results.items():
        rows.append(
            {
                "Model": model,
                "Horizon": horizon_label,
                "RMSE (mg/dL)": round(metrics.get("RMSE", np.nan), 3),
                "MAE (mg/dL)": round(metrics.get("MAE", np.nan), 3),
                "MARD (%)": round(metrics.get("MARD", np.nan), 3),
                "Zone A (%)": round(metrics.get("Zone_A", np.nan), 1),
                "Zone B (%)": round(metrics.get("Zone_B", np.nan), 1),
            }
        )
    df = pd.DataFrame(rows).sort_values("RMSE (mg/dL)").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_clarke_ega(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    ax: plt.Axes = None,
) -> plt.Axes:
    """Plot Clarke Error Grid."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(y_true, y_pred, alpha=0.4, s=10, color="steelblue")
    ax.set_xlim(0, 400)
    ax.set_ylim(0, 400)
    ax.plot([0, 400], [0, 400], "k-", linewidth=0.8)
    ax.plot([0, 400], [0, 400 * 1.2], "k--", linewidth=0.6)
    ax.plot([0, 400], [0, 400 * 0.8], "k--", linewidth=0.6)
    ax.axvline(70, color="gray", linewidth=0.5, linestyle=":")
    ax.axvline(180, color="gray", linewidth=0.5, linestyle=":")
    ax.axhline(70, color="gray", linewidth=0.5, linestyle=":")
    ax.axhline(180, color="gray", linewidth=0.5, linestyle=":")

    zones = clarke_ega(y_true, y_pred)
    label = "\n".join([f"Zone {k}: {v}%" for k, v in zones.items()])
    ax.text(
        0.02, 0.97, label,
        transform=ax.transAxes,
        va="top", fontsize=8,
        bbox=dict(boxstyle="round", fc="white", alpha=0.7),
    )
    ax.set_xlabel("Reference BG (mg/dL)")
    ax.set_ylabel("Predicted BG (mg/dL)")
    ax.set_title(f"Clarke EGA – {model_name}")
    return ax


def plot_predictions(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    n_samples: int = 200,
    title: str = "Blood Glucose Predictions",
) -> plt.Figure:
    """Overlay multiple model predictions on the true series."""
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(min(n_samples, len(y_true)))
    ax.plot(x, y_true[:n_samples], "k-", linewidth=1.5, label="Reference", zorder=10)
    colors = plt.cm.tab10.colors
    for i, (name, pred) in enumerate(predictions.items()):
        ax.plot(x, pred[:n_samples], linewidth=1.0,
                color=colors[i % len(colors)], label=name, alpha=0.8)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Blood Glucose (mg/dL)")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=3)
    ax.axhline(70, color="blue", linewidth=0.6, linestyle="--", label="Hypo threshold")
    ax.axhline(180, color="red", linewidth=0.6, linestyle="--", label="Hyper threshold")
    plt.tight_layout()
    return fig


def plot_rmse_bar(
    summary_df: pd.DataFrame,
    horizon_label: str = "",
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5))
    models = summary_df["Model"]
    rmses = summary_df["RMSE (mg/dL)"]
    colors = ["#2ecc71" if r == rmses.min() else "#3498db" for r in rmses]
    bars = ax.barh(models, rmses, color=colors)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_xlabel("RMSE (mg/dL)")
    ax.set_title(f"Model RMSE Comparison – {horizon_label}")
    ax.invert_yaxis()
    plt.tight_layout()
    return fig
