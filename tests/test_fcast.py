import numpy as np
import pandas as pd
import pytest

from fcast import data, metrics
from fcast.backtest import compare, make_origins, run_model
from fcast.models import GBRForecaster, Naive, SeasonalMean, SeasonalNaive


@pytest.fixture(scope="module")
def series():
    return data.make_synthetic(n_days=600, seed=1)


def test_synthetic_is_reproducible():
    pd.testing.assert_series_equal(data.make_synthetic(seed=3), data.make_synthetic(seed=3))


def test_naive_and_seasonal_naive(series):
    assert (Naive().fit(series).predict(3) == series.iloc[-1]).all()
    sn = SeasonalNaive().fit(series).predict(14)
    assert np.allclose(sn[:7], series.iloc[-7:].to_numpy())
    assert np.allclose(sn[7:], sn[:7])


def test_origins_are_ordered_and_fit_in_series():
    origins = make_origins(100, 50, 10, 10)
    assert origins == [50, 60, 70, 80, 90]
    with pytest.raises(ValueError):
        make_origins(20, 15, 10, 5)


@pytest.mark.parametrize("factory", [Naive, SeasonalNaive, SeasonalMean, GBRForecaster])
def test_no_lookahead_leakage(series, factory):
    """Forecasts at an origin must be identical even if every FUTURE value is destroyed."""
    horizon, origin = 14, 400
    a = run_model(factory, series, origin, horizon, step=1000)[0].y_pred

    tampered = series.copy()
    tampered.iloc[origin:] = 1e6  # wreck the future
    b = run_model(factory, tampered, origin, horizon, step=1000)[0].y_pred
    assert np.allclose(a, b)


def test_folds_never_overlap_train_and_test(series):
    for f in run_model(SeasonalNaive, series, 300, 14, 14):
        assert f.origin == len(f.y_train)
        assert len(f.y_true) == len(f.y_pred) == 14


def test_metrics_known_values():
    assert metrics.mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)
    assert metrics.rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    assert metrics.mase([10, 12], [10, 12], [1, 2, 3, 4]) == 0.0
    with pytest.raises(ValueError):
        metrics.mase([1], [1], [5, 5, 5])


def test_seasonal_models_beat_naive_on_seasonal_data(series):
    board = compare(
        {"naive": Naive, "seasonal_naive": SeasonalNaive, "seasonal_mean": SeasonalMean, "gbr": GBRForecaster},
        series,
        initial_train=365,
        horizon=14,
        step=28,
    )
    assert board.loc["seasonal_naive", "mae"] < board.loc["naive", "mae"]
    assert board.loc["seasonal_mean", "mae"] < board.loc["seasonal_naive", "mae"]
    assert board.loc["gbr", "mae"] < board.loc["naive", "mae"]
    assert (board["mase"] > 0).all()


def test_load_csv_fills_gaps_and_rejects_duplicates(tmp_path):
    p = tmp_path / "a.csv"
    pd.DataFrame({"date": ["2024-01-01", "2024-01-03"], "value": [1.0, 3.0]}).to_csv(p, index=False)
    s = data.load_csv(str(p))
    assert len(s) == 3 and s.iloc[1] == 1.0  # gap forward-filled

    q = tmp_path / "b.csv"
    pd.DataFrame({"date": ["2024-01-01", "2024-01-01"], "value": [1.0, 2.0]}).to_csv(q, index=False)
    with pytest.raises(ValueError):
        data.load_csv(str(q))
