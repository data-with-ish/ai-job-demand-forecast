"""Feature engineering for the global gradient-boosting model.

The model predicts year-over-year log growth,

    target_t = log(postings_t) - log(postings_{t-12})

Differencing against the same month last year removes seasonality and level,
so the trees only have to learn growth patterns that transfer across
occupations. Predicted levels are rebuilt as ``log y_{t-12} + predicted growth``.

Every feature for time ``t`` is computed by one function, ``feature_row``,
which reads ``logy`` only at indices ``< t``. The same function builds training
rows and the rows used during recursive forecasting, so there is a single code
path and no way for the target to leak into its own features.
"""

from __future__ import annotations

import numpy as np

MIN_T = 18  # earliest usable index: yoy_l6 reaches back to t - 6 - 12

AI_FEATURES = ["ai_level", "ai_yoy", "ai_chg3"]
BASE_FEATURES = [
    "occ", "month_sin", "month_cos",
    "yoy_l1", "yoy_l2", "yoy_l3", "yoy_l6", "yoy_mean6", "mom_l1",
]


def feature_names(use_ai: bool) -> list[str]:
    return BASE_FEATURES + (AI_FEATURES if use_ai else [])


def feature_row(
    logy: np.ndarray,
    ai: np.ndarray,
    t: int,
    occ_code: int,
    month: int,
    use_ai: bool = True,
) -> list[float]:
    """Features for predicting ``logy[t]``. Uses ``logy[:t]`` and ``ai[:t+1]`` only."""

    def yoy(k: int) -> float:
        return logy[t - k] - logy[t - k - 12]

    row = [
        float(occ_code),
        np.sin(2 * np.pi * month / 12),
        np.cos(2 * np.pi * month / 12),
        yoy(1), yoy(2), yoy(3), yoy(6),
        float(np.mean([yoy(k) for k in range(1, 7)])),
        logy[t - 1] - logy[t - 2],
    ]
    if use_ai:
        row += [ai[t], ai[t] - ai[t - 12], ai[t] - ai[t - 3]]
    return row


def build_training_frame(
    logy: np.ndarray, ai: np.ndarray, months: np.ndarray, end: int, use_ai: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Rows for every occupation and every ``t`` in ``[MIN_T, end)``."""
    X, y = [], []
    for occ in range(logy.shape[0]):
        for t in range(MIN_T, end):
            X.append(feature_row(logy[occ], ai, t, occ, int(months[t]), use_ai))
            y.append(logy[occ, t] - logy[occ, t - 12])
    return np.asarray(X), np.asarray(y)
