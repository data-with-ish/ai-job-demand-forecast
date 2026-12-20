"""What-if forecasts under different paths for AI adoption."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Panel

# Multiplier on the recent pace of adoption.
SCENARIOS = {"Slow adoption": 0.4, "Base": 1.0, "Fast adoption": 1.8}
DECAY = 0.95  # momentum fades by 5% each month


def adoption_path(ai_history: np.ndarray, h: int, multiplier: float, cap: float = 0.95) -> np.ndarray:
    """Continue the AI adoption index from its last value.

    Base pace = average monthly gain over the last six months, fading with
    ``DECAY``. The scenario multiplier scales that pace. The index is capped
    so it stays a plausible share.
    """
    pace = float(np.mean(np.diff(ai_history[-7:])))
    increments = multiplier * pace * DECAY ** np.arange(1, h + 1)
    return np.minimum(ai_history[-1] + np.cumsum(increments), cap)


def future_months(panel: Panel, h: int) -> tuple[pd.DatetimeIndex, np.ndarray]:
    dates = pd.date_range(panel.dates[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")
    return dates, dates.month.values


def scenario_forecasts(
    panel: Panel, model, h: int = 12, q: np.ndarray | None = None
) -> pd.DataFrame:
    """Forecast ``h`` months ahead under every scenario with an already fitted model.

    If ``q`` (conformal quantiles per horizon step) is given, 80% prediction
    intervals ``lo`` and ``hi`` are added around each scenario's forecast.
    """
    dates, months = future_months(panel, h)
    vol = np.std(np.diff(panel.logy, axis=1), axis=1)
    rows = []
    for scen, mult in SCENARIOS.items():
        path = adoption_path(panel.ai, h, mult)
        log_pred = model.predict(h, path, months)
        pred = np.exp(log_pred)
        for i, occ in enumerate(panel.occupations):
            for k in range(h):
                row = {
                    "model": model.name,
                    "scenario": scen,
                    "occupation": occ,
                    "group": panel.groups[i],
                    "date": dates[k],
                    "ai_adoption": path[k],
                    "forecast": pred[i, k],
                }
                if q is not None:
                    row["lo"] = float(np.exp(log_pred[i, k] - q[k] * vol[i]))
                    row["hi"] = float(np.exp(log_pred[i, k] + q[k] * vol[i]))
                rows.append(row)
    return pd.DataFrame(rows)


def scenario_summary(panel: Panel, fc: pd.DataFrame) -> pd.DataFrame:
    """Percent change of the final forecast month versus the last observed month."""
    last = pd.Series(panel.levels[:, -1], index=panel.occupations)
    # Compare with the latest observed month that has the same calendar month,
    # so seasonality cancels out.
    end_date = fc["date"].max()
    ref_idx = next(
        i for i in range(panel.n_time - 1, panel.n_time - 13, -1)
        if panel.dates[i].month == end_date.month
    )
    ref = pd.Series(panel.levels[:, ref_idx], index=panel.occupations)
    end = fc[fc["date"] == end_date].pivot(index="occupation", columns="scenario", values="forecast")
    out = (end.div(ref, axis=0) - 1) * 100
    out = out[list(SCENARIOS)].round(1)
    out.insert(0, "group", [panel.groups[panel.occupations.index(o)] for o in out.index])
    out["spread_pts"] = (out["Fast adoption"] - out["Slow adoption"]).round(1)
    return out.sort_values("Base").reset_index()
