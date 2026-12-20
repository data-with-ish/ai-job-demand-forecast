"""End-to-end pipeline: data -> backtest -> intervals -> scenarios -> figures.

    python run_pipeline.py                     # synthetic data
    python run_pipeline.py --data my_panel.csv # your own data (see data.py)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ai_job_forecast import conformal, evaluate, plots, scenarios
from ai_job_forecast.data import generate_panel, load_panel, to_panel
from ai_job_forecast.models import GlobalGBM, SarimaxAI, default_models

ALPHA = 0.2  # 80% prediction intervals


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="CSV with date, occupation, postings, ai_adoption")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--horizon", type=int, default=12, help="backtest horizon in months")
    ap.add_argument("--origins", type=int, default=12, help="number of backtest origins")
    ap.add_argument("--step", type=int, default=2, help="months between backtest origins")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if args.data:
        df = load_panel(args.data)
    else:
        df = generate_panel(seed=args.seed)
        Path("data").mkdir(exist_ok=True)
        df.to_csv("data/synthetic_panel.csv", index=False)
    panel = to_panel(df)
    print(f"Panel: {len(panel.occupations)} occupations x {panel.n_time} months "
          f"({panel.dates[0]:%Y-%m} to {panel.dates[-1]:%Y-%m})")

    # 1. Rolling-origin backtest, with the AI path both known and forecast
    print("Backtesting (refits every model at every origin; a few minutes)...")
    bt = evaluate.backtest(panel, default_models(), args.horizon, args.origins, args.step)
    bt.drop(columns=["scale"]).to_csv(out / "backtest_rows.csv", index=False)
    overall = evaluate.summarise(bt, ["model", "ai_path"]).sort_values(["ai_path", "mase"])
    by_group = evaluate.summarise(bt, ["model", "ai_path", "group"])
    by_step = evaluate.summarise(bt[bt["ai_path"] == "assumed"], ["model", "step"])
    by_origin = evaluate.summarise(bt[bt["ai_path"] == "assumed"], ["model", "origin"])
    by_origin.to_csv(out / "metrics_by_origin.csv", index=False)
    overall.to_csv(out / "metrics_overall.csv", index=False)
    by_group.to_csv(out / "metrics_by_group.csv", index=False)
    by_step.to_csv(out / "metrics_by_horizon_step.csv", index=False)
    print("\nBacktest metrics:\n", overall.to_string(index=False))

    # 2. Prediction intervals and an honest out-of-sample coverage check
    bt_int = conformal.add_intervals(bt, alpha=ALPHA)
    cov_all = conformal.coverage_summary(bt_int, ["model"])
    cov_bucket = conformal.coverage_summary(bt_int, ["model", "step_bucket"])
    cov_all.to_csv(out / "interval_coverage.csv", index=False)
    cov_bucket.to_csv(out / "interval_coverage_by_horizon.csv", index=False)
    print(f"\nOut-of-sample coverage of {100 * (1 - ALPHA):.0f}% intervals:\n", cov_all.to_string(index=False))

    # 3. Scenario forecasts with intervals, using the models that take the AI index
    print("\nFitting final models on all history and forecasting 12 months...")
    all_fc = []
    for model in (GlobalGBM(use_ai=True).fit(panel, panel.n_time), SarimaxAI().fit(panel, panel.n_time)):
        q = conformal.final_quantiles(bt, model.name, 12, ALPHA)
        all_fc.append(scenarios.scenario_forecasts(panel, model, h=12, q=q))
    fc = pd.concat(all_fc, ignore_index=True)
    fc.to_csv(out / "scenario_forecasts.csv", index=False)

    # SARIMAX drives the figures: best AI-aware backtest score, and linear in the
    # AI index so it extrapolates to scenario paths outside the training range.
    sar_fc = fc[fc["model"] == "SARIMAX + AI index"]
    summary = scenarios.scenario_summary(panel, sar_fc)
    gbm_summary = scenarios.scenario_summary(panel, fc[fc["model"] == "GBM + AI index"])
    summary.to_csv(out / "scenario_summary_sarimax.csv", index=False)
    gbm_summary.to_csv(out / "scenario_summary_gbm.csv", index=False)
    agree = summary[["occupation", "group", "Base"]].merge(
        gbm_summary[["occupation", "Base"]], on="occupation", suffixes=("_sarimax", "_gbm")
    )
    agree.to_csv(out / "model_agreement_base_case.csv", index=False)
    print("\n% change in postings, 12 months ahead (SARIMAX + AI index):\n", summary.to_string(index=False))

    # 4. Figures
    plots.plot_history(panel, fig_dir)
    plots.plot_backtest(overall, by_group, fig_dir)
    picks = ["Translators", "Content Writers", "Customer Service Reps",
             "ML Engineers", "Data Scientists", "Registered Nurses"]
    picks = [p for p in picks if p in panel.occupations] or panel.occupations[:6]
    plots.plot_scenarios(panel, sar_fc, fig_dir, picks)
    plots.plot_change(summary, fig_dir)
    plots.plot_coverage(cov_bucket, fig_dir, nominal=100 * (1 - ALPHA))
    print(f"\nDone. Tables and figures are in {out}/")


if __name__ == "__main__":
    main()
