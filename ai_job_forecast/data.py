"""Panel data: a synthetic generator plus a loader for real data.

Expected schema (one row per occupation per month):

    date          first day of the month (YYYY-MM-01)
    occupation    occupation name
    postings      number of job postings in that month
    ai_adoption   economy-wide AI adoption index in [0, 1] (same for every
                  occupation in a given month), e.g. share of firms using
                  generative AI from a business survey
    group         optional label (Exposed / Complementary / Low exposure),
                  used only for reporting, never as a model feature

The bundled generator creates SYNTHETIC data so the project runs anywhere.
It is not a measurement of the real labour market. To use real data, build a
CSV in the schema above and pass it with ``--data``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["date", "occupation", "postings", "ai_adoption"]


@dataclass(frozen=True)
class OccupationSpec:
    base: float          # postings per month at the start of the sample
    trend: float         # underlying annual log-growth, before AI
    season_amp: float    # amplitude of seasonality (log scale)
    season_phase: float  # month at which the seasonal sine crosses zero
    ai_beta: float       # log change in postings per +1.0 of AI adoption
    covid_sens: float    # sensitivity to the 2020 hiring shock
    noise: float         # idiosyncratic monthly noise (log scale)
    group: str


# Effect sizes are illustrative assumptions, chosen so that tasks which are
# easy to automate lose postings and AI-building roles gain them.
OCCUPATIONS: dict[str, OccupationSpec] = {
    "Customer Service Reps": OccupationSpec(9000, 0.00, 0.06, 1, -0.55, 0.9, 0.035, "Exposed"),
    "Content Writers":       OccupationSpec(2600, 0.02, 0.05, 2, -0.60, 0.8, 0.045, "Exposed"),
    "Translators":           OccupationSpec(900,  0.00, 0.04, 3, -0.70, 0.7, 0.050, "Exposed"),
    "Paralegals":            OccupationSpec(1800, 0.01, 0.04, 2, -0.35, 0.8, 0.040, "Exposed"),
    "Bookkeeping Clerks":    OccupationSpec(3400, -0.02, 0.07, 1, -0.45, 0.9, 0.035, "Exposed"),
    "Graphic Designers":     OccupationSpec(2100, 0.01, 0.05, 2, -0.30, 0.9, 0.040, "Exposed"),
    "Software Developers":   OccupationSpec(14000, 0.03, 0.04, 2, -0.10, 0.7, 0.030, "Complementary"),
    "Data Scientists":       OccupationSpec(3800, 0.06, 0.04, 2, 0.30, 0.6, 0.040, "Complementary"),
    "ML Engineers":          OccupationSpec(900,  0.10, 0.04, 2, 0.90, 0.5, 0.055, "Complementary"),
    "Registered Nurses":     OccupationSpec(21000, 0.02, 0.03, 1, 0.05, 0.3, 0.020, "Low exposure"),
    "Electricians":          OccupationSpec(6500, 0.02, 0.06, 4, 0.02, 0.6, 0.025, "Low exposure"),
    "Truck Drivers":         OccupationSpec(12000, 0.00, 0.05, 3, -0.02, 0.7, 0.025, "Low exposure"),
}


def adoption_curve(t: np.ndarray, midpoint: float = 86.0, steepness: float = 9.0) -> np.ndarray:
    """Logistic AI adoption index. ``t`` counts months from the first month."""
    return 0.02 + 0.60 / (1.0 + np.exp(-(t - midpoint) / steepness))


def generate_panel(
    seed: int = 42, start: str = "2018-01-01", end: str = "2026-10-01"
) -> pd.DataFrame:
    """Create a synthetic monthly panel of postings by occupation."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="MS")
    n = len(dates)
    t = np.arange(n)

    ai = np.clip(adoption_curve(t) + rng.normal(0, 0.004, n), 0, 1)

    # Economy-wide hiring climate: slow AR(1) wobble shared by all occupations.
    common = np.zeros(n)
    for i in range(1, n):
        common[i] = 0.85 * common[i - 1] + rng.normal(0, 0.012)

    # 2020 shock that decays over about a year.
    covid = np.zeros(n)
    shock_start = int(np.where(dates == pd.Timestamp("2020-03-01"))[0][0])
    for k in range(n - shock_start):
        covid[shock_start + k] = -0.55 * np.exp(-k / 5.0)

    frames = []
    for name, p in OCCUPATIONS.items():
        season = p.season_amp * np.sin(2 * np.pi * (dates.month.values - p.season_phase) / 12)
        log_postings = (
            np.log(p.base)
            + p.trend * t / 12
            + season
            + p.ai_beta * ai
            + p.covid_sens * covid
            + common
            + rng.normal(0, p.noise, n)
        )
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "occupation": name,
                    "postings": np.round(np.exp(log_postings)).astype(int),
                    "ai_adoption": ai.round(4),
                    "group": p.group,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def load_panel(path: str | Path) -> pd.DataFrame:
    """Read and validate a panel CSV in the schema described at the top."""
    df = pd.read_csv(path, parse_dates=["date"])
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if (df["postings"] <= 0).any():
        raise ValueError("postings must be strictly positive (the models work in logs)")
    if df.groupby("date")["ai_adoption"].nunique().max() > 1:
        raise ValueError("ai_adoption must be identical across occupations within a month")
    counts = df.groupby("occupation")["date"].nunique()
    if counts.nunique() > 1:
        raise ValueError("every occupation must cover the same months")
    if "group" not in df.columns:
        df["group"] = "All"
    return df.sort_values(["occupation", "date"]).reset_index(drop=True)


@dataclass
class Panel:
    """Array view of the panel used by every model."""

    occupations: list[str]
    groups: list[str]
    dates: pd.DatetimeIndex
    months: np.ndarray      # calendar month (1-12) per time step
    logy: np.ndarray        # (n_occupations, n_months) log postings
    ai: np.ndarray          # (n_months,) AI adoption index

    @property
    def n_time(self) -> int:
        return self.logy.shape[1]

    @property
    def levels(self) -> np.ndarray:
        return np.exp(self.logy)


def to_panel(df: pd.DataFrame) -> Panel:
    wide = df.pivot(index="occupation", columns="date", values="postings")
    ai = df.drop_duplicates("date").set_index("date")["ai_adoption"].sort_index()
    groups = df.drop_duplicates("occupation").set_index("occupation")["group"]
    dates = pd.DatetimeIndex(wide.columns)
    return Panel(
        occupations=list(wide.index),
        groups=[groups[o] for o in wide.index],
        dates=dates,
        months=dates.month.values,
        logy=np.log(wide.values.astype(float)),
        ai=ai.values.astype(float),
    )
