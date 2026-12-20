"""Prediction intervals by split-conformal calibration on backtest errors.

Each backtest forecast has a normalised error score

    score = |log actual - log forecast| / vol

where ``vol`` is the occupation's month-to-month volatility in the training
window. The interval is ``forecast * exp(+/- q * vol)``, with ``q`` the
finite-sample-corrected ``1 - alpha`` quantile of past scores at the same
horizon step.

No look-ahead: when building the interval for a forecast made at origin ``c``,
only errors that had already been *observed* at ``c`` are used, meaning
forecasts from earlier origins ``c_k`` whose target month ``c_k + h - 1`` is
before ``c``. This mimics what a forecaster could have done at the time, so the
coverage reported on those same forecasts is an honest out-of-sample check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def add_scores(bt: pd.DataFrame) -> pd.DataFrame:
    out = bt.copy()
    out["score"] = (out["log_actual"] - out["log_forecast"]).abs() / out["vol"]
    return out


def add_intervals(bt: pd.DataFrame, alpha: float = 0.2, min_cal: int = 20) -> pd.DataFrame:
    """Add ``lo`` and ``hi`` columns (NaN where too few observed errors exist)."""
    out = add_scores(bt[bt["ai_path"] == "assumed"])
    out["lo"] = np.nan
    out["hi"] = np.nan
    for (_, h), g in out.groupby(["model", "step"]):
        for c in sorted(g["c"].unique()):
            cal = g.loc[g["c"] + h <= c, "score"].to_numpy()
            if len(cal) < min_cal:
                continue
            q = _quantile(cal, alpha)
            idx = g.index[g["c"] == c]
            out.loc[idx, "lo"] = np.exp(out.loc[idx, "log_forecast"] - q * out.loc[idx, "vol"])
            out.loc[idx, "hi"] = np.exp(out.loc[idx, "log_forecast"] + q * out.loc[idx, "vol"])
    return out


def coverage_summary(bt_int: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    d = bt_int.dropna(subset=["lo"]).copy()
    d["covered"] = (d["actual"] >= d["lo"]) & (d["actual"] <= d["hi"])
    d["width_pct"] = (d["hi"] - d["lo"]) / d["forecast"] * 100
    d["step_bucket"] = pd.cut(d["step"], [0, 4, 8, 12], labels=["1-4", "5-8", "9-12"])
    out = d.groupby(by, observed=True).agg(
        coverage=("covered", "mean"), width_pct=("width_pct", "mean"), n=("covered", "size")
    )
    out["coverage"] = (out["coverage"] * 100).round(1)
    out["width_pct"] = out["width_pct"].round(1)
    return out.reset_index()


def final_quantiles(
    bt: pd.DataFrame, model_name: str, horizon: int, alpha: float = 0.2
) -> np.ndarray:
    """Per-step conformal quantiles using every backtest error observed by the end of the data."""
    d = add_scores(bt[(bt["model"] == model_name) & (bt["ai_path"] == "assumed")])
    return np.array([_quantile(d.loc[d["step"] == h, "score"].to_numpy(), alpha) for h in range(1, horizon + 1)])
