# Advanced Blood Glucose Prediction

Extended version of [dongsikchoi/Blood-Glucose-Prediction-LSTM](https://github.com/dongsikchoi/Blood-Glucose-Prediction-LSTM).

Adds transformer-based models, a temporal convolutional network, gradient-boosting ensembles, and three ensemble combiners on top of the original RNN/LSTM/GRU baselines.

---

## Prediction task

| Setting | Value |
|---|---|
| CGM device | Dexcom G5 (5-min intervals) |
| Lookback window | 6 steps = 30 min |
| Prediction horizons | 15 min · 30 min · 60 min |
| Input features | Glucose, Insulin, Meal (carbs) |
| Evaluation | RMSE · MAE · MARD · Clarke EGA |

---

## Model catalogue

### Baselines (original study)
| Model | Description |
|---|---|
| VanillaRNN | Single-layer Elman RNN |
| LSTM | Single-layer LSTM |
| StackedLSTM | Two-layer LSTM |
| BiLSTM | Bidirectional LSTM |
| GRU | Gated Recurrent Unit |

### Advanced neural (new)
| Model | Description |
|---|---|
| AttentionLSTM | Stacked LSTM + multi-head self-attention over time |
| TCN | Temporal Convolutional Network with dilated causal convolutions (dilation 1→2→4→8…) |

### Transformer family (new)
| Model | Description |
|---|---|
| Transformer | Encoder-only Transformer with sinusoidal positional encoding |
| PatchTST | Patch-based Transformer — splits the series into fixed-length patches to reduce sequence length seen by attention (Nie et al., ICLR 2023) |

### Gradient boosting (new)
| Model | Description |
|---|---|
| XGBoost | Extreme gradient boosting on flattened lookback features |
| LightGBM | Light gradient-boosted machine |
| RandomForest | Scikit-learn random forest |
| ExtraTrees | Extremely randomised trees |

### Ensemble combiners (new)
| Model | Description |
|---|---|
| WeightedEnsemble | Bayesian-optimised (Nelder-Mead) convex combination of base neural models |
| StackingEnsemble | Ridge meta-learner trained on out-of-fold base predictions |
| NeuralEnsemble | Small MLP meta-learner that learns to combine base model outputs |

---

## Project structure

```
Blood-Glucose-Prediction/
├── notebooks/
│   └── Blood_Glucose_Prediction_Advanced.ipynb   # Main notebook (all models)
├── models/
│   ├── baselines.py          # VanillaRNN, LSTM, StackedLSTM, BiLSTM, GRU
│   ├── attention_lstm.py     # LSTM + MultiHeadAttention
│   ├── tcn.py                # Temporal Convolutional Network
│   ├── transformer_ts.py     # Encoder-only Transformer
│   ├── patchtst.py           # PatchTST
│   ├── ml_models.py          # XGBoost, LightGBM, RF, ExtraTrees
│   └── ensemble.py           # WeightedEnsemble, StackingEnsemble, NeuralEnsemble
├── utils/
│   ├── preprocessing.py      # DataPipeline, sequence builder, synthetic CGM generator
│   └── evaluation.py         # RMSE, MAE, MARD, Clarke EGA, plotting
├── data/
│   └── data_loader.py        # Loader for real BG_Sample*.csv / BG_sample*.xlsx files
├── predictions/              # Output CSVs and plots (generated at runtime)
└── requirements.txt
```

---

## Quick start

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Blood_Glucose_Prediction_Advanced.ipynb
```

Run all cells. Synthetic CGM data is generated automatically — no real patient data required. To use real data, see the comment in **Section 1 · Data** of the notebook.

---

## Using real patient data

The original study provides per-patient CSV/XLSX files in the format used by the Dexcom G5 Clarity export. Pass the path to `load_real_data()`:

```python
from utils.preprocessing import load_real_data
df = load_real_data('data/BG_Sample46.csv')
```

The loader handles Korean high/low strings (`높음`/`낮음`), caps glucose to [60, 400] mg/dL, and returns a clean DataFrame with columns `Timestamp, Glucose, Insulin, Meal`.

---

## References

1. Clarke et al. (1987). *Evaluating Clinical Accuracy of Systems for Self-Monitoring of Blood Glucose*. Diabetes Care.
2. Bai et al. (2018). *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*. arXiv:1803.01271.
3. Nie et al. (2023). *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers*. ICLR 2023.
4. Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS 2017.
5. Dongsik Choi (2021). *Blood Glucose Prediction LSTM*. GitHub.
