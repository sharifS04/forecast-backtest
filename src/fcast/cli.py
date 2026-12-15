"""Run a backtest and print a leaderboard.

Usage:
    python -m fcast.cli                         # synthetic demo data
    python -m fcast.cli --csv my.csv --date-col date --value-col sales
"""

from __future__ import annotations

import argparse

from . import data, tracking
from .backtest import compare
from .models import GBRForecaster, Naive, SeasonalMean, SeasonalNaive


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv")
    p.add_argument("--date-col", default="date")
    p.add_argument("--value-col", default="value")
    p.add_argument("--initial-train", type=int, default=365)
    p.add_argument("--horizon", type=int, default=14)
    p.add_argument("--step", type=int, default=14)
    p.add_argument("--mlflow", action="store_true")
    a = p.parse_args()

    series = data.load_csv(a.csv, a.date_col, a.value_col) if a.csv else data.make_synthetic()
    factories = {
        "naive": Naive,
        "seasonal_naive": SeasonalNaive,
        "seasonal_mean": SeasonalMean,
        "gbr": GBRForecaster,
    }
    board = compare(factories, series, a.initial_train, a.horizon, a.step)
    print(board.round(3).to_string())

    params = {k: v for k, v in vars(a).items() if k != "mlflow"} | {"n_points": len(series)}
    path = tracking.log_run(params, board.to_dict(orient="index"), use_mlflow=a.mlflow)
    print(f"\nrun saved to {path}")


if __name__ == "__main__":
    main()
