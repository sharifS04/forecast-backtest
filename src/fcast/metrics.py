"""Forecast accuracy metrics."""

from __future__ import annotations

import numpy as np


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def smape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    denom = (np.abs(y) + np.abs(yhat)) / 2
    return float(np.mean(np.where(denom == 0, 0, np.abs(y - yhat) / np.where(denom == 0, 1, denom))))


def mase(y, yhat, y_train, season: int = 1) -> float:
    """Mean absolute scaled error: MAE relative to the in-sample seasonal-naive MAE.

    < 1 means better than the seasonal-naive baseline on the training data.
    """
    y_train = np.asarray(y_train, float)
    scale = np.mean(np.abs(y_train[season:] - y_train[:-season]))
    if scale == 0:
        raise ValueError("training series is constant; MASE undefined")
    return float(mae(y, yhat) / scale)
