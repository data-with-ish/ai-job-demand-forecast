"""Rolling-origin backtest and error metrics."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .data import Panel


def smape(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(2 * np.abs(pred - actual) / (np.abs(actual) + np.abs(pred))) * 100)


def mase_scale(levels_train: np.ndarray) -> float:
    """In-sample MAE of the seasonal naive forecast (lag 12), the MASE denominator."""
    return float(np.mean(np.abs(levels_train[12:] - levels_train[:-12])))


def backtest(
    panel: Panel, models: list, horizon: int = 6, n_origins: int = 6, step: int = 3
) -> pd.DataFrame:
    """Refit every model at each origin and forecast the next ``horizon`` months.

    Origins are spaced ``step`` months apart and end so that the last test
    window finishes at the end of the data. Returns one row per
    (origin, model, occupation, horizon step).

    The observed AI adoption path is supplied for the test window, so scores
    answer: "if we knew how AI adoption would evolve, how good is the
    forecast?" Scenario forecasts later replace it with assumed paths.
    """
    n = panel.n_time
    origins = [n - horizon - step * k for k in range(n_origins)][::-1]
    levels = panel.levels
    rows = []
    for c in origins:
        scales = [mase_scale(levels[i, :c]) for i in range(len(panel.occupations))]
        for proto in models:
            model = copy.deepcopy(proto).fit(panel, c)
            pred = np.exp(model.predict(horizon, panel.ai[c : c + horizon], panel.months[c : c + horizon]))
            for i, occ in enumerate(panel.occupations):
                for k in range(horizon):
                    rows.append(
                        {
                            "origin": panel.dates[c].strftime("%Y-%m"),
                            "model": model.name,
                            "occupation": occ,
                            "group": panel.groups[i],
                            "step": k + 1,
                            "actual": levels[i, c + k],
                            "forecast": pred[i, k],
                            "scale": scales[i],
                        }
                    )
    return pd.DataFrame(rows)


def summarise(bt: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Aggregate backtest rows into sMAPE, MAE and MASE."""
    d = bt.assign(
        abs_err=(bt["forecast"] - bt["actual"]).abs(),
        s=2 * (bt["forecast"] - bt["actual"]).abs() / (bt["forecast"].abs() + bt["actual"].abs()),
    )
    d["mase_term"] = d["abs_err"] / d["scale"]
    out = d.groupby(by).agg(smape=("s", "mean"), mae=("abs_err", "mean"), mase=("mase_term", "mean"))
    out["smape"] *= 100
    return out.round(3).reset_index()
