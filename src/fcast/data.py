"""Data: a synthetic demand generator (for demos/tests) and a CSV loader."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic(n_days: int = 730, seed: int = 0, noise: float = 4.0) -> pd.Series:
    """Daily 'demand' with trend + weekly + yearly seasonality + noise. Fully reproducible."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    weekly = np.array([0, -5, -8, -3, 6, 18, 12])[t % 7]
    yearly = 6 * np.sin(2 * np.pi * t / 365.25)
    y = 100 + 0.05 * t + weekly + yearly + rng.normal(0, noise, n_days)
    idx = pd.date_range("2023-01-01", periods=n_days, freq="D")
    return pd.Series(y, index=idx, name="demand")


def load_csv(path: str, date_col: str = "date", value_col: str = "value") -> pd.Series:
    """Load a daily series from CSV, sorted, with a complete daily index (gaps forward-filled)."""
    df = pd.read_csv(path, parse_dates=[date_col]).sort_values(date_col)
    if df[date_col].duplicated().any():
        raise ValueError("duplicate dates in input")
    s = df.set_index(date_col)[value_col].astype(float)
    s = s.asfreq("D").ffill()
    if s.isna().any():
        raise ValueError("series has leading missing values")
    s.name = value_col
    return s
