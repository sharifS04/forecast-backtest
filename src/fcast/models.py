"""Forecasters. Each exposes fit(history: pd.Series) and predict(horizon) -> np.ndarray.

`fit` only ever sees data up to the forecast origin, which is what keeps backtests honest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

SEASON = 7  # weekly seasonality for daily data


class Forecaster:
    name = "base"

    def fit(self, history: pd.Series) -> "Forecaster":
        raise NotImplementedError

    def predict(self, horizon: int) -> np.ndarray:
        raise NotImplementedError


class Naive(Forecaster):
    """Tomorrow looks like today."""

    name = "naive"

    def fit(self, history):
        self.last = float(history.iloc[-1])
        return self

    def predict(self, horizon):
        return np.full(horizon, self.last)


class SeasonalNaive(Forecaster):
    """Each day looks like the same weekday last week."""

    name = "seasonal_naive"

    def __init__(self, season: int = SEASON):
        self.season = season

    def fit(self, history):
        self.tail = history.to_numpy()[-self.season :]
        return self

    def predict(self, horizon):
        reps = int(np.ceil(horizon / self.season))
        return np.tile(self.tail, reps)[:horizon]


class SeasonalMean(Forecaster):
    """Average of the same weekday over the last k weeks, plus a drift term for trend."""

    name = "seasonal_mean"

    def __init__(self, weeks: int = 4, season: int = SEASON):
        self.weeks, self.season = weeks, season

    def fit(self, history):
        y = history.to_numpy()
        n = self.weeks * self.season
        if len(y) < n + self.season:
            raise ValueError("not enough history")
        recent = y[-n:].reshape(self.weeks, self.season)
        self.profile = recent.mean(axis=0)
        # weekly drift: change in weekly average level across the window
        self.drift = (recent[-1].mean() - recent[0].mean()) / max(self.weeks - 1, 1)
        return self

    def predict(self, horizon):
        out = np.empty(horizon)
        for h in range(horizon):
            week_ahead = h // self.season + 1
            out[h] = self.profile[h % self.season] + self.drift * (week_ahead + (self.weeks - 1) / 2)
        return out


class GBRForecaster(Forecaster):
    """Gradient boosting on lag features, forecasting recursively.

    Target is the deviation from the same-weekday mean of the previous 4 weeks, so the trees only
    need to learn residual structure (trees can't extrapolate trends on their own).
    All features at time t are built from values strictly before t.
    """

    name = "gbr"
    MIN_HISTORY = 5 * SEASON

    def __init__(self, n_estimators: int = 150, max_depth: int = 3, seed: int = 0):
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.05, subsample=0.8, random_state=seed
        )

    @staticmethod
    def _features(past: np.ndarray, dow: int) -> tuple[np.ndarray, float]:
        """Return (feature vector, baseline) for predicting the next value after `past`."""
        base = np.mean([past[-SEASON * k] for k in (1, 2, 3, 4)])
        feats = [
            past[-1] - base,
            past[-2] - base,
            past[-SEASON] - base,
            np.mean(past[-SEASON:]) - base,
            np.mean(past[-SEASON * 4 :]) - np.mean(past[-SEASON * 5 : -SEASON]),  # recent trend
            dow,
        ]
        return np.array(feats, dtype=float), float(base)

    def fit(self, history):
        y = history.to_numpy(dtype=float)
        if len(y) <= self.MIN_HISTORY + 10:
            raise ValueError("not enough history")
        dows = history.index.dayofweek.to_numpy()
        X, t = [], []
        for i in range(self.MIN_HISTORY, len(y)):
            f, base = self._features(y[:i], dows[i])
            X.append(f)
            t.append(y[i] - base)
        self.model.fit(np.array(X), np.array(t))
        self._history = y.copy()
        self._next_dow = (int(dows[-1]) + 1) % 7
        return self

    def predict(self, horizon):
        past = list(self._history)
        out = []
        for h in range(horizon):
            f, base = self._features(np.array(past), (self._next_dow + h) % 7)
            yhat = base + float(self.model.predict(f.reshape(1, -1))[0])
            out.append(yhat)
            past.append(yhat)
        return np.array(out)


def default_models() -> list[Forecaster]:
    return [Naive(), SeasonalNaive(), SeasonalMean(), GBRForecaster()]
