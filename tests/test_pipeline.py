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
