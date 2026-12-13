# 0. Configuración e importaciones
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.graphics.gofplots import qqplot

SEED=42
def make_features(history, idx, first_month):
    vals = np.asarray(history, dtype=float)
    row = {}
    for lag in [1, 2, 3, 6, 12]:
        row[f"lag_{lag}"] = vals[idx-lag]
    for window in [3, 6, 12]:
        past = vals[idx-window:idx]
        row[f"rolling_mean_{window}"] = past.mean()
        row[f"rolling_std_{window}"] = past.std(ddof=0)
    dt = first_month + pd.DateOffset(months=idx)
    row["month_sin"] = np.sin(2*np.pi*dt.month/12)
    row["month_cos"] = np.cos(2*np.pi*dt.month/12)
    row["trend"] = idx
    return row

def forecast_hgb(train_values, horizon, first_month):
    values = list(np.asarray(train_values, dtype=float))
    X, target = [], []
    for i in range(12, len(values)):
        X.append(make_features(values, i, first_month))
        target.append(values[i])
    model = HistGradientBoostingRegressor(
        max_iter=150, learning_rate=.05, max_leaf_nodes=7,
        l2_regularization=1.0, random_state=SEED
    )
    model.fit(pd.DataFrame(X), np.asarray(target))
    preds = []
    for _ in range(horizon):
        idx = len(values)
        x_next = pd.DataFrame([make_features(values, idx, first_month)])
        pred = max(0.0, float(model.predict(x_next)[0]))
        preds.append(pred)
        values.append(pred)
    return np.asarray(preds)

def forecast_seasonal_naive(train_values, horizon):
    values = list(np.asarray(train_values, dtype=float))
    preds = []
    for _ in range(horizon):
        pred = float(values[-12])
        preds.append(pred)
        values.append(pred)
    return np.asarray(preds)

