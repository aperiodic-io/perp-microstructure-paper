"""Figures for the paper, written as PDF to paper/figures/. Every value comes from results/."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})
BLUE, RED, GREY, BLACK = "#1f4e79", "#a12a2a", "#8c8c8c", "#000000"


def fig_universe():
    d = pd.read_csv(RES / "universe_daily.csv", parse_dates=["date"])
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True)
    ax[0].plot(d.date, d.n, color=BLACK)
    ax[0].plot(d.date, d.n_listed, color=GREY, ls="--")
    ax[0].set_ylabel("Contracts")
    ax[0].legend(["In the universe", "With data"], frameon=False, loc="upper left")
    ax[0].set_title("Panel A. Number of contracts", loc="left")
    ax[1].semilogy(d.date, d.dv_avg_min / 1e6, color=BLACK)
    ax[1].semilogy(d.date, d.dv_total / 1e6, color=BLUE, alpha=0.6)
    ax[1].set_ylabel("USD million per day")
    ax[1].legend(["Least-traded contract in the universe (30-day average)", "All universe contracts, total"],
                 frameon=False, loc="center left", bbox_to_anchor=(0.22, 0.5))
    ax[1].set_title("Panel B. Daily dollar volume", loc="left")
    fig.savefig(FIG / "fig1_universe.pdf")
    plt.close(fig)


def fig_tdist():
    g = pd.read_csv(RES / "grid_mt.csv")
    t = g.t.dropna().values
    # The controlled family leaves out the own-return columns, which the controls absorb.
    tc = g[~g.own_return.astype(bool)].t_ctrl.dropna().values
    lim = 5.0
    assert np.abs(np.concatenate([t, tc])).max() < lim, "a t-statistic lies outside the plotted range"
    x = np.linspace(-lim, lim, 400)
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.8), sharey=True)
    for a, v, title in ((ax[0], t, "Panel A. Without controls"), (ax[1], tc, "Panel B. With controls")):
        bins = np.arange(-lim, lim + 0.25, 0.25)
        a.hist(v, bins=bins, density=True, color=GREY, edgecolor="white", lw=0.3)
        a.plot(x, stats.norm.pdf(x), color=RED)
        a.set_xlim(-lim, lim)
        a.set_xlabel("t-statistic")
        a.set_title(title, loc="left")
    ax[0].set_ylabel("Density")
    fig.savefig(FIG / "fig2_tdist.pdf")
    plt.close(fig)


def fig_link():
    g = pd.read_csv(RES / "grid_mt.csv")
    g = g[~g.own_return.astype(bool)]
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    for a, (col, title) in zip(ax, (("t", "Panel A. Without controls"), ("t_ctrl", "Panel B. With controls"))):
        for h, c, m in ((1, GREY, "o"), (20, BLACK, "^")):
            s = g[g.h == h]
            a.scatter(s.corr_zp, s[col], s=6, color=c, marker=m, lw=0, alpha=0.8, label=f"{h}-day horizon")
        a.axhline(0, color=GREY, lw=0.5)
        for v in (-1.96, 1.96):
            a.axhline(v, color=GREY, lw=0.4, ls=":")
        a.set_xlabel("Correlation of signal with price z-score")
        a.set_title(title, loc="left")
    ax[0].set_ylabel("t-statistic")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_link.pdf")
    plt.close(fig)


def fig_split():
    g = pd.read_csv(RES / "grid_mt.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.1))
    for a, (bA, bB, title) in zip(ax, (("t_A", "t_B", "Panel A. Without controls"),
                                       ("t_ctrl_A", "t_ctrl_B", "Panel B. With controls"))):
        if bA not in g:
            continue
        s = g if bA == "t_A" else g[~g.own_return.astype(bool)]
        a.scatter(s[bA], s[bB], s=4, color=BLACK, alpha=0.5, lw=0)
        lim = np.nanmax(np.abs(g[["t_A", "t_B", "t_ctrl_A", "t_ctrl_B"]].values)) * 1.05
        a.axhline(0, color=GREY, lw=0.5)
        a.axvline(0, color=GREY, lw=0.5)
        for v in (-1.96, 1.96):
            a.axhline(v, color=GREY, lw=0.4, ls=":")
            a.axvline(v, color=GREY, lw=0.4, ls=":")
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
        a.set_xlabel("t-statistic, June 2020 to May 2023")
        a.set_ylabel("t-statistic, June 2023 to November 2026")
        a.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_split.pdf")
    plt.close(fig)


def fig_horizon(spec):
    """Slopes by horizon, BTC-hedged target with controls, for the columns that pass the
    Benjamini-Hochberg procedure in that family at any horizon (at most five)."""
    g = pd.read_csv(RES / "grid_mt_res.csv")
    g = g[~g.own_return.astype(bool)]
    passed = g[g.bh_c.fillna(False).astype(bool)][["dataset", "column"]].drop_duplicates()
    best = g.merge(passed).groupby(["dataset", "column"]).t_ctrl.apply(lambda s: s.abs().max())
    keep = best.sort_values(ascending=False).head(5).reset_index()[["dataset", "column"]]
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 3.2))
    hs = [1, 2, 3, 5, 10, 20]
    colors = [BLACK, BLUE, RED, GREY, "#4d7c0f"]
    n = len(keep)
    for k, ((_, it), c) in enumerate(zip(keep.iterrows(), colors)):
        s = g[(g.dataset == it.dataset) & (g.column == it.column)].set_index("h").reindex(hs)
        se = s.b_ctrl / s.t_ctrl
        x = np.arange(len(hs)) + (k - n / 2) * 0.07
        ax.errorbar(x, s.b_ctrl, yerr=1.96 * se, color=c, marker="o", ms=3, capsize=2, lw=0.9,
                    label=it.column)
    ax.axhline(0, color=GREY, lw=0.5)
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels([f"{h}" for h in hs])
    ax.set_xlabel("Horizon (days)")
    ax.set_ylabel("Slope with controls, BTC-hedged return")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    fig.savefig(FIG / "fig5_horizon.pdf")
    plt.close(fig)


def fig_cum(spec):
    r = pd.read_parquet(DATA_DIR / "portfolio_returns.parquet").set_index("date")
    r.index = pd.to_datetime(r.index)
    names = spec["figure_strategies"]
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 3.2))
    colors = [BLACK, BLUE, RED, GREY, "#4d7c0f"]
    for (name, label), c in zip(names, colors):
        g = r[f"{name}|gross"]
        # Every series at 10% annualized volatility, measured on June 2020 to May 2023 only.
        g = g * (0.10 / np.sqrt(365)) / g[g.index < pd.Timestamp("2023-06-01")].std()
        ax.plot(r.index, g.cumsum(), color=c, label=label)
    ax.axvline(pd.Timestamp("2023-06-01"), color=GREY, lw=0.6, ls="--")
    ax.set_ylabel("Cumulative return at 10% volatility")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(FIG / "fig6_cumulative.pdf")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    spec = json.load(open(RES / "portfolio_spec.json")) if (RES / "portfolio_spec.json").exists() else None
    fig_universe()
    fig_tdist()
    fig_link()
    fig_split()
    if spec:
        fig_horizon(spec)
        if (DATA_DIR / "portfolio_returns.parquet").exists():
            fig_cum(spec)


if __name__ == "__main__":
    main()
