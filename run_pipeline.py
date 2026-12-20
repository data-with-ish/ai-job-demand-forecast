"""End-to-end pipeline: data -> backtest -> scenarios -> figures.

    python run_pipeline.py                     # synthetic data
    python run_pipeline.py --data my_panel.csv # your own data (see data.py)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ai_job_forecast import evaluate, plots, scenarios
from ai_job_forecast.data import generate_panel, load_panel, to_panel
from ai_job_forecast.models import GlobalGBM, SarimaxAI, default_models


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="CSV with date, occupation, postings, ai_adoption")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--horizon", type=int, default=6, help="backtest horizon in months")
    ap.add_argument("--origins", type=int, default=6, help="number of backtest origins")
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

    # 1. Rolling-origin backtest
    print("Backtesting (this refits every model at every origin)...")
    bt = evaluate.backtest(panel, default_models(), horizon=args.horizon, n_origins=args.origins)
    bt.to_csv(out / "backtest_rows.csv", index=False)
    overall = evaluate.summarise(bt, ["model"]).sort_values("mase")
    by_group = evaluate.summarise(bt, ["model", "group"])
    by_step = evaluate.summarise(bt, ["model", "step"])
    overall.to_csv(out / "metrics_overall.csv", index=False)
    by_group.to_csv(out / "metrics_by_group.csv", index=False)
    by_step.to_csv(out / "metrics_by_horizon_step.csv", index=False)
    print("\nOverall backtest metrics:\n", overall.to_string(index=False))
    print("\nsMAPE by group:\n", by_group.pivot(index="model", columns="group", values="smape").round(2))

    # 2. Scenario forecasts with models that use the AI index
    print("\nFitting final models on all history and forecasting 12 months...")
    all_fc = []
    for model in (GlobalGBM(use_ai=True).fit(panel, panel.n_time), SarimaxAI().fit(panel, panel.n_time)):
        all_fc.append(scenarios.scenario_forecasts(panel, model, h=12))
    fc = pd.concat(all_fc, ignore_index=True)
    fc.to_csv(out / "scenario_forecasts.csv", index=False)

    # SARIMAX has the best backtest score among the AI-aware models and, being
    # linear in the AI index, extrapolates sensibly to scenario paths outside the
    # range seen in training, which trees cannot do. It drives the figures.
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
    print("\nBase case, SARIMAX vs GBM:\n", agree.to_string(index=False))

    # 3. Figures
    plots.plot_history(panel, fig_dir)
    plots.plot_backtest(overall, by_group, fig_dir)
    picks = ["Translators", "Content Writers", "Customer Service Reps",
             "ML Engineers", "Data Scientists", "Registered Nurses"]
    picks = [p for p in picks if p in panel.occupations] or panel.occupations[:6]
    plots.plot_scenarios(panel, sar_fc, fig_dir, picks)
    plots.plot_change(summary, fig_dir)
    print(f"\nDone. Tables and figures are in {out}/")


if __name__ == "__main__":
    main()
