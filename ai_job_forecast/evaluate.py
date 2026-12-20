"""Rolling-origin backtest and error metrics."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .data import Panel
from .scenarios import adoption_path


def mase_scale(levels_train: np.ndarray) -> float:
    """In-sample MAE of the seasonal naive forecast (lag 12), the MASE denominator."""
    return float(np.mean(np.abs(levels_train[12:] - levels_train[:-12])))


def backtest(
    panel: Panel, models: list, horizon: int = 12, n_origins: int = 12, step: int = 2
) -> pd.DataFrame:
    """Refit every model at each origin and forecast the next ``horizon`` months.

    Each forecast is produced under two assumptions about AI adoption:

    * ``observed``: the true adoption path is supplied. Scores answer "if we
      knew how adoption would evolve, how good is the forecast?" This is
      optimistic, because nobody knows the future path.
    * ``assumed``: the path is itself forecast from data available at the origin
      (recent pace, fading over time). This is what a real forecaster could do.

    Models that ignore the AI index give identical forecasts under both.

    Origins are spaced ``step`` months apart and end so the last test window
    finishes at the end of the data. Returns one row per
    (origin, model, ai_path, occupation, horizon step).
    """
    n = panel.n_time
    origins = [n - horizon - step * k for k in range(n_origins)][::-1]
    levels = panel.levels
    rows = []
    for c in origins:
        scales = [mase_scale(levels[i, :c]) for i in range(len(panel.occupations))]
        vol = np.std(np.diff(panel.logy[:, :c], axis=1), axis=1)  # scale for intervals
        months_f = panel.months[c : c + horizon]
        assumed = adoption_path(panel.ai[:c], horizon, 1.0)
        for proto in models:
            model = copy.deepcopy(proto).fit(panel, c)
            preds = {"observed": model.predict(horizon, panel.ai[c : c + horizon], months_f)}
            preds["assumed"] = (
                model.predict(horizon, assumed, months_f) if model.uses_ai else preds["observed"]
            )
            for path, log_pred in preds.items():
                for i, occ in enumerate(panel.occupations):
                    for k in range(horizon):
                        rows.append(
                            {
                                "c": c,
                                "origin": panel.dates[c].strftime("%Y-%m"),
                                "model": model.name,
                                "ai_path": path,
                                "occupation": occ,
                                "group": panel.groups[i],
                                "step": k + 1,
                                "actual": levels[i, c + k],
                                "forecast": float(np.exp(log_pred[i, k])),
                                "log_actual": panel.logy[i, c + k],
                                "log_forecast": float(log_pred[i, k]),
                                "scale": scales[i],
                                "vol": vol[i],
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
