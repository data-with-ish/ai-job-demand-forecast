"""Forecasting models behind one small interface.

Every model implements

    fit(panel, c)                        learn from time steps [0, c)
    predict(h, ai_future, months_future) log-postings for steps c .. c+h-1,
                                         shape (n_occupations, h)

``ai_future`` is the AI adoption path assumed for the forecast window. In a
backtest it is the observed path; for scenario forecasts it is an assumption.
Models that ignore AI simply ignore it.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .data import Panel
from .features import build_training_frame, feature_row, feature_names


class SeasonalNaive:
    """Same month last year. The baseline every other model has to beat."""

    name = "Seasonal naive"
    uses_ai = False

    def fit(self, panel: Panel, c: int) -> "SeasonalNaive":
        self.logy = panel.logy[:, :c]
        return self

    def predict(self, h, ai_future, months_future):
        last_year = self.logy[:, -12:]
        reps = int(np.ceil(h / 12))
        return np.tile(last_year, reps)[:, :h]


class ETS:
    """Per-occupation Holt-Winters on log postings (damped trend, additive season)."""

    name = "ETS (Holt-Winters)"
    uses_ai = False

    def fit(self, panel: Panel, c: int) -> "ETS":
        self.fits = []
        for i in range(panel.logy.shape[0]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = ExponentialSmoothing(
                    panel.logy[i, :c],
                    trend="add",
                    damped_trend=True,
                    seasonal="add",
                    seasonal_periods=12,
                    initialization_method="estimated",
                ).fit()
            self.fits.append(m)
        return self

    def predict(self, h, ai_future, months_future):
        return np.vstack([m.forecast(h) for m in self.fits])


class SarimaxAI:
    """Per-occupation seasonal ARIMA with the AI adoption index as a regressor."""

    name = "SARIMAX + AI index"
    uses_ai = True

    def __init__(self, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)):
        self.order, self.seasonal_order = order, seasonal_order

    def fit(self, panel: Panel, c: int) -> "SarimaxAI":
        self.fits = []
        exog = panel.ai[:c].reshape(-1, 1)
        for i in range(panel.logy.shape[0]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = SARIMAX(
                    panel.logy[i, :c],
                    exog=exog,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False, maxiter=200)
            self.fits.append(m)
        return self

    def predict(self, h, ai_future, months_future):
        exog = np.asarray(ai_future, dtype=float).reshape(-1, 1)[:h]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.vstack([m.forecast(h, exog=exog) for m in self.fits])


class GlobalGBM:
    """One gradient-boosting model shared by all occupations.

    Forecasts recursively: each predicted month is appended to the history and
    feeds the lag features of the next month.
    """

    def __init__(self, use_ai: bool = True, seed: int = 0):
        self.use_ai = use_ai
        self.uses_ai = use_ai
        self.seed = seed
        self.name = "GBM + AI index" if use_ai else "GBM (no AI index)"

    def fit(self, panel: Panel, c: int) -> "GlobalGBM":
        self.c = c
        self.logy = panel.logy[:, :c].copy()
        self.ai_hist = panel.ai[:c].copy()
        self.months_hist = panel.months[:c].copy()
        X, y = build_training_frame(panel.logy, panel.ai, panel.months, c, self.use_ai)
        self.feature_names = feature_names(self.use_ai)
        self.model = HistGradientBoostingRegressor(
            max_depth=4,
            learning_rate=0.05,
            max_iter=300,
            min_samples_leaf=15,
            l2_regularization=1.0,
            categorical_features=[0],  # column 0 is the occupation code
            random_state=self.seed,
        ).fit(X, y)
        return self

    def predict(self, h, ai_future, months_future):
        n_occ = self.logy.shape[0]
        ext = np.concatenate([self.logy, np.full((n_occ, h), np.nan)], axis=1)
        ai = np.concatenate([self.ai_hist, np.asarray(ai_future, dtype=float)[:h]])
        months = np.concatenate([self.months_hist, np.asarray(months_future)[:h]])
        for step in range(h):
            t = self.c + step
            X = np.asarray(
                [feature_row(ext[i], ai, t, i, int(months[t]), self.use_ai) for i in range(n_occ)]
            )
            ext[:, t] = ext[:, t - 12] + self.model.predict(X)
        return ext[:, self.c : self.c + h]


def default_models() -> list:
    return [SeasonalNaive(), ETS(), SarimaxAI(), GlobalGBM(use_ai=False), GlobalGBM(use_ai=True)]
