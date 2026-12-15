# fcast: Time-Series Forecasting with Leakage-Safe Backtesting

Forecast daily demand and compare models **honestly**. Naive baselines vs a gradient-boosting model, evaluated with walk-forward backtesting, with tests that prove there is no look-ahead leakage.

**Stack:** Python, pandas, NumPy, scikit-learn, pytest, GitHub Actions (optional MLflow tracking)

## Why this project exists

Most beginner forecasting projects look great because they leak future information or never compare against a simple baseline. This one is built around the opposite habits:

- **Baselines first**: naive, seasonal-naive and a seasonal-mean model. A fancy model must beat these.
- **Walk-forward backtesting**: fit on the past only, score the next 14 days, roll forward, repeat across many folds.
- **A leakage test**: `test_no_lookahead_leakage` destroys all future values and asserts the forecasts do not change.
- **Scale-free metrics**: MAE, RMSE, sMAPE and MASE (MASE < 1 means better than seasonal-naive on the training data).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export PYTHONPATH=src

python -m fcast.cli                                                    # synthetic demo
python -m fcast.cli --csv sales.csv --date-col date --value-col units  # your data
pytest -q
```

Every run is saved to `runs/*.json` (parameters + metrics). Add `--mlflow` (after `pip install mlflow`) to log to MLflow too.

## Results (synthetic data)

Daily series with trend, weekly + yearly seasonality and noise; 26 folds, 14-day horizon, expanding window.

| Model | MAE | RMSE | sMAPE | MASE |
|---|---|---|---|---|
| **gbr** (lag features, recursive) | **3.72** | 4.60 | 2.9% | 0.82 |
| seasonal_mean (4-week profile + drift) | 3.99 | 4.83 | 3.1% | 0.88 |
| seasonal_naive | 4.57 | 5.53 | 3.5% | 1.00 |
| naive | 9.10 | 11.39 | 7.0% | 2.00 |

**Reading this honestly:** on synthetic data with known structure, the ML model wins by a modest margin (about 8% lower MAE than the simple seasonal-mean model). That is the usual real-world story too: simple seasonal baselines capture most of the signal, and ML adds a little on top. **Replace this table with results from real data** (retail sales, energy demand, web traffic) and write up where the model helps and where it doesn't.

## Design notes

- `GBRForecaster` predicts the *deviation from the same-weekday 4-week mean*, because tree models can't extrapolate trends on their own. All features at time *t* use values strictly before *t*.
- Multi-step forecasts are recursive (each prediction feeds the next step's lags).
- `fit()` only ever receives `series.iloc[:origin]`, so leakage is prevented structurally, then verified by a test.

## What I'd improve next

- Prediction intervals (quantile regression or conformal prediction)
- Direct multi-horizon models vs recursive, compared on the same folds
- Holiday and promotion features, and external regressors
- Compare against statsmodels ETS/ARIMA and a Prophet-style model
- Hyperparameter search *inside* each fold's training window (nested validation)

## Project layout

```
src/fcast/
  data.py       synthetic generator + CSV loader
  models.py     Naive, SeasonalNaive, SeasonalMean, GBRForecaster
  backtest.py   walk-forward folds + leaderboard
  metrics.py    MAE, RMSE, sMAPE, MASE
  tracking.py   JSON run logs (+ optional MLflow)
  cli.py        command-line entry point
tests/          leakage, fold integrity, metric values, model ordering
```
