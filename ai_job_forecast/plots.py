"""Figures saved to ``outputs/figures``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import Panel

GROUP_COLORS = {"Exposed": "#c0392b", "Complementary": "#1f77b4", "Low exposure": "#7f8c8d", "All": "#444444"}
SCENARIO_COLORS = {"Slow adoption": "#7f8c8d", "Base": "#1f77b4", "Fast adoption": "#c0392b"}

plt.rcParams.update(
    {"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
     "grid.alpha": 0.25, "font.size": 9, "figure.dpi": 130}
)


def _save(fig, out_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / name, bbox_inches="tight")
    plt.close(fig)


def plot_history(panel: Panel, out_dir: Path) -> None:
    n = len(panel.occupations)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.4 * rows), sharex=True)
    for ax, i in zip(axes.ravel(), range(n)):
        ax.plot(panel.dates, panel.levels[i], color=GROUP_COLORS[panel.groups[i]], lw=1.3)
        ax.set_title(f"{panel.occupations[i]}", fontsize=9)
        ax2 = ax.twinx()
        ax2.fill_between(panel.dates, panel.ai, color="#f1c40f", alpha=0.18)
        ax2.set_ylim(0, 1)
        ax2.set_yticks([])
        ax2.grid(False)
        ax2.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Monthly job postings (line) against AI adoption index (yellow area)", y=1.0)
    _save(fig, out_dir, "01_history.png")


def plot_backtest(metrics: pd.DataFrame, by_group: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    order = metrics.sort_values("mase")["model"].tolist()
    m = metrics.set_index("model").loc[order]
    axes[0].barh(m.index, m["mase"], color="#1f77b4")
    axes[0].invert_yaxis()
    axes[0].axvline(1.0, color="black", lw=0.8, ls="--")
    axes[0].set_title("Overall MASE (lower is better; 1.0 = seasonal naive in-sample)")
    for y, v in enumerate(m["mase"]):
        axes[0].text(v, y, f" {v:.2f}", va="center")

    piv = by_group.pivot(index="model", columns="group", values="smape").loc[order]
    x = np.arange(len(piv))
    w = 0.8 / len(piv.columns)
    for j, g in enumerate(piv.columns):
        axes[1].bar(x + j * w, piv[g], w, label=g, color=GROUP_COLORS.get(g))
    axes[1].set_xticks(x + w * (len(piv.columns) - 1) / 2)
    axes[1].set_xticklabels(piv.index, rotation=20, ha="right")
    axes[1].set_title("sMAPE (%) by occupation group")
    axes[1].legend(frameon=False)
    _save(fig, out_dir, "02_backtest.png")


def plot_scenarios(panel: Panel, fc: pd.DataFrame, out_dir: Path, picks: list[str]) -> None:
    cols = 3
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.9 * rows), sharex=True)
    for ax, occ in zip(axes.ravel(), picks):
        i = panel.occupations.index(occ)
        recent = slice(-36, None)
        ax.plot(panel.dates[recent], panel.levels[i][recent], color="black", lw=1.4, label="Observed")
        for scen, color in SCENARIO_COLORS.items():
            s = fc[(fc["occupation"] == occ) & (fc["scenario"] == scen)]
            ax.plot(s["date"], s["forecast"], color=color, lw=1.6, label=scen)
        ax.set_title(f"{occ} ({panel.groups[i]})", fontsize=9)
    axes.ravel()[0].legend(frameon=False, fontsize=8)
    fig.suptitle("12-month forecast under three AI-adoption paths", y=1.0)
    _save(fig, out_dir, "03_scenarios.png")


def plot_change(summary: pd.DataFrame, out_dir: Path) -> None:
    s = summary.sort_values("Base", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(s))
    colors = [GROUP_COLORS[g] for g in s["group"]]
    ax.barh(y, s["Base"], color=colors, alpha=0.9)
    scen = s[["Slow adoption", "Base", "Fast adoption"]]
    ax.errorbar(
        s["Base"], y,
        xerr=[s["Base"] - scen.min(axis=1), scen.max(axis=1) - s["Base"]],
        fmt="none", ecolor="black", capsize=3, lw=1,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(s["occupation"])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("% change in postings, 12 months ahead vs same month last year (bar = base, whiskers = slow to fast)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values() if c != "#444444"]
    ax.legend(handles, [g for g in GROUP_COLORS if g != "All"], frameon=False, loc="lower right")
    _save(fig, out_dir, "04_change_by_occupation.png")
