"""Walk-forward (expanding window) backtesting.

For each fold we pick a forecast origin t, fit on y[:t] ONLY, and score the next `horizon` points.
Because the model never sees y[t:], there is no look-ahead leakage by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics
from .models import Forecaster


@dataclass
class Fold:
    origin: int  # index of first test point
    train_end: pd.Timestamp
    y_true: np.ndarray
    y_pred: np.ndarray
    y_train: np.ndarray


def make_origins(n: int, initial_train: int, horizon: int, step: int) -> list[int]:
    if initial_train + horizon > n:
        raise ValueError("series too short for initial_train + horizon")
    return list(range(initial_train, n - horizon + 1, step))


def run_model(model_factory, series: pd.Series, initial_train: int, horizon: int, step: int) -> list[Fold]:
    folds = []
    for origin in make_origins(len(series), initial_train, horizon, step):
        train = series.iloc[:origin]  # strictly the past
        test = series.iloc[origin : origin + horizon]
        model: Forecaster = model_factory()
        model.fit(train)
        folds.append(Fold(origin, train.index[-1], test.to_numpy(), model.predict(horizon), train.to_numpy()))
    return folds


def score(folds: list[Fold], season: int = 7) -> dict:
    per_fold = [
        {
            "mae": metrics.mae(f.y_true, f.y_pred),
            "rmse": metrics.rmse(f.y_true, f.y_pred),
            "smape": metrics.smape(f.y_true, f.y_pred),
            "mase": metrics.mase(f.y_true, f.y_pred, f.y_train, season),
        }
        for f in folds
    ]
    df = pd.DataFrame(per_fold)
    out = {k: float(df[k].mean()) for k in df.columns}
    out["mae_std"] = float(df["mae"].std(ddof=0))
    out["n_folds"] = len(folds)
    return out


def compare(model_factories: dict, series: pd.Series, initial_train: int = 365, horizon: int = 14, step: int = 14):
    """Backtest every model on the same folds; return a leaderboard DataFrame (sorted by MAE)."""
    rows = {}
    for name, factory in model_factories.items():
        rows[name] = score(run_model(factory, series, initial_train, horizon, step))
    return pd.DataFrame(rows).T.sort_values("mae")
