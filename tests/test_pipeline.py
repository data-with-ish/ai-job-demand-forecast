import numpy as np
import pandas as pd
import pytest

from ai_job_forecast.data import generate_panel, load_panel, to_panel
from ai_job_forecast.features import MIN_T, feature_row
from ai_job_forecast.models import GlobalGBM, SeasonalNaive
from ai_job_forecast.scenarios import SCENARIOS, adoption_path


@pytest.fixture(scope="module")
def panel():
    return to_panel(generate_panel(seed=1))


def test_generated_panel_matches_schema(tmp_path):
    df = generate_panel(seed=1)
    path = tmp_path / "p.csv"
    df.to_csv(path, index=False)
    loaded = load_panel(path)
    assert {"date", "occupation", "postings", "ai_adoption"} <= set(loaded.columns)
    assert (loaded["postings"] > 0).all()


def test_loader_rejects_nonpositive_postings(tmp_path):
    df = generate_panel(seed=1)
    df.loc[0, "postings"] = 0
    path = tmp_path / "bad.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_panel(path)


def test_features_do_not_see_the_target(panel):
    """Changing y[t] and anything later must not change the features for time t."""
    t = 60
    base = feature_row(panel.logy[0], panel.ai, t, 0, int(panel.months[t]))
    tampered = panel.logy[0].copy()
    tampered[t:] += 5.0
    again = feature_row(tampered, panel.ai, t, 0, int(panel.months[t]))
    assert base == again


def test_seasonal_naive_repeats_last_year(panel):
    c = 80
    m = SeasonalNaive().fit(panel, c)
    pred = m.predict(6, panel.ai[c : c + 6], panel.months[c : c + 6])
    np.testing.assert_allclose(pred, panel.logy[:, c - 12 : c - 6])


def test_gbm_forecast_shape_and_finite(panel):
    c = panel.n_time - 6
    m = GlobalGBM(use_ai=True).fit(panel, c)
    pred = m.predict(6, panel.ai[c:], panel.months[c:])
    assert pred.shape == (len(panel.occupations), 6)
    assert np.isfinite(pred).all()


def test_scenarios_are_ordered_and_capped(panel):
    paths = {k: adoption_path(panel.ai, 12, v) for k, v in SCENARIOS.items()}
    assert paths["Slow adoption"][-1] < paths["Base"][-1] < paths["Fast adoption"][-1]
    assert all((p <= 0.95).all() for p in paths.values())


def test_min_t_is_enough_history(panel):
    assert panel.n_time > MIN_T + 24


# ---- backtest paths and conformal intervals --------------------------------

from ai_job_forecast import conformal, evaluate  # noqa: E402
from ai_job_forecast.models import ETS  # noqa: E402


@pytest.fixture(scope="module")
def small_bt(panel):
    models = [SeasonalNaive(), GlobalGBM(use_ai=True)]
    return evaluate.backtest(panel, models, horizon=4, n_origins=8, step=1)


def test_models_without_ai_ignore_the_path(small_bt):
    d = small_bt[small_bt["model"] == "Seasonal naive"]
    obs = d[d["ai_path"] == "observed"]["forecast"].to_numpy()
    ass = d[d["ai_path"] == "assumed"]["forecast"].to_numpy()
    np.testing.assert_allclose(obs, ass)


def test_ai_model_depends_on_the_path(small_bt):
    d = small_bt[small_bt["model"] == "GBM + AI index"]
    obs = d[d["ai_path"] == "observed"]["forecast"].to_numpy()
    ass = d[d["ai_path"] == "assumed"]["forecast"].to_numpy()
    assert not np.allclose(obs, ass)


def test_intervals_never_use_unobserved_errors(small_bt):
    """Intervals at origin c must not change if errors not yet realised at c are altered."""
    base = conformal.add_intervals(small_bt, alpha=0.2, min_cal=5)
    assert base["lo"].notna().any()
    cj = sorted(base["c"].unique())[-2]
    tampered = small_bt.copy()
    # an error from origin ck at step h is only known once ck + h <= cj
    unknown = tampered["c"] + tampered["step"] > cj
    unknown &= tampered["c"] < cj  # earlier origins whose window is still running
    unknown |= tampered["c"] >= cj  # the current and later origins
    tampered.loc[unknown & (tampered["c"] != cj), "log_actual"] += 3.0
    again = conformal.add_intervals(tampered, alpha=0.2, min_cal=5)
    a = base[base["c"] == cj].sort_values(["model", "occupation", "step"])
    b = again[again["c"] == cj].sort_values(["model", "occupation", "step"])
    np.testing.assert_allclose(a[["lo", "hi"]].to_numpy(), b[["lo", "hi"]].to_numpy(), equal_nan=True)


def test_interval_contains_forecast(small_bt):
    d = conformal.add_intervals(small_bt, alpha=0.2, min_cal=5).dropna(subset=["lo"])
    assert ((d["lo"] <= d["forecast"]) & (d["forecast"] <= d["hi"])).all()


def test_wider_intervals_for_lower_alpha(small_bt):
    wide = conformal.add_intervals(small_bt, alpha=0.05, min_cal=5).dropna(subset=["lo"])
    narrow = conformal.add_intervals(small_bt, alpha=0.4, min_cal=5).dropna(subset=["lo"])
    wide_w = ((wide["hi"] - wide["lo"]) / wide["forecast"]).mean()
    narrow_w = ((narrow["hi"] - narrow["lo"]) / narrow["forecast"]).mean()
    assert wide_w > narrow_w
