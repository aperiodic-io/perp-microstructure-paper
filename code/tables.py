"""Write every table and every number quoted in the text from results/ into paper/.

paper/numbers.tex   \\newcommand macros for each number the prose quotes
paper/tables/*.tex  table bodies included by main.tex
Nothing in the paper is typed by hand: rerunning the pipeline and this script updates it.
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "paper"
TAB = OUT / "tables"
DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
HS = [1, 2, 3, 5, 10, 20]

NAMES = {
    "basis": "Basis", "derivative_price": "Mark and index price", "flow": "Flow",
    "funding": "Funding", "impact": "Price impact", "l1_imbalance": "Top-of-book imbalance",
    "l1_liquidity": "Spread and depth", "l1_price": "Top of book", "l2_imbalance": "Order book imbalance",
    "l2_liquidity": "Order book depth", "open_interest": "Open interest", "range": "Price range",
    "returns": "Returns and volatility", "run_structure": "Trade runs", "slippage": "Slippage",
    "trade_size": "Trade size", "updownticks": "Upticks and downticks", "ohlcv": "OHLCV",
}
ORDER = list(NAMES)


def tt(s: str) -> str:
    # Underscores may break a long column name across lines in a paragraph column.
    return r"\texttt{" + s.replace("_", r"\_\allowbreak{}") + "}"


def f(x, d=3, sign=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    if round(x, d) == 0:
        x = 0.0
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def ft(x, d=2):
    if x is None or not np.isfinite(x):
        return ""
    return "(" + f"{x:.{d}f}".replace("-", "$-$") + ")"


WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def word(n) -> str:
    """Small counts in words, as the journal spells them in the text."""
    n = int(round(float(n)))
    return WORDS[n] if 0 <= n <= 10 else f"{n:,}"


def comma(n) -> str:
    return f"{int(round(n)):,}"


def longdate(d) -> str:
    if isinstance(d, str):
        d = date.fromisoformat(d[:10])
    return f"{d:%B} {d.day}, {d.year}"


class Numbers:
    def __init__(self):
        self.lines = []

    def __setitem__(self, k, v):
        v = str(v)
        # A typeset minus sign for negative numbers.
        if len(v) > 1 and v[0] == "-" and (v[1].isdigit() or v[1] == "."):
            v = "$-$" + v[1:]
        self.lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")

    def write(self):
        (OUT / "numbers.tex").write_text("% Written by code/tables.py. Do not edit.\n" + "\n".join(self.lines) + "\n")


def table_sample(N: Numbers):
    t = pd.read_csv(RES / "table1.csv")
    u = json.load(open(RES / "universe.json"))
    s = json.load(open(RES / "sample.json"))
    N["sampleStart"] = longdate(s["first"])
    N["sampleEnd"] = longdate(s["last"])
    N["nDays"] = comma(s["T"])
    N["firstFull"] = longdate(u["first_full_100"])
    N["nContracts"] = comma(u["contracts"])
    N["nFirstOfMonth"] = comma(u["first_of_month"])
    N["firstARB"] = longdate(u["first_bar"]["ARB"])
    N["firstPEPE"] = longdate(u["first_bar"]["1000PEPE"])
    N["nDelisted"] = comma(u["delisted_in_sample"])
    N["nRows"] = comma(u["universe_rows"])
    N["yClipShare"] = f"{u['y_clip_share_1d'] * 100:.1f}"
    full = t[t.year == 0].iloc[0]
    first = t[t.year == t[t.year > 0].year.min()].iloc[0]
    N["nPerDayFirst"] = f"{first.contracts_per_day:.0f}"
    N["dvMedianFull"] = f"{full.dv_median_musd:.0f}"
    N["sigmaMedianFull"] = f"{full.sigma_median_pct:.1f}"
    N["betaMedianFull"] = f"{full.beta_median:.1f}"
    N["halfSpreadMedian"] = f"{u['half_spread_bps_median']:.1f}"
    N["halfSpreadPSeventyFive"] = f"{u['half_spread_bps_p75']:.1f}"
    N["bpsPerTwoHundredths"] = f"{0.02 * u['sigma_median'] * 1e4:.0f}"
    rows = []
    for _, r in t.iterrows():
        lab = "Full sample" if r.year == 0 else str(int(r.year))
        rows.append(" & ".join([lab, comma(r.days), f"{r.contracts_per_day:.0f}", comma(r.contracts),
                                f"{r.dv_total_busd:.1f}", f"{r.dv_median_musd:.0f}", f"{r.dv_avg_min_musd:.1f}",
                                f"{r.ret_sd_pct:.2f}", f"{r.beta_median:.2f}"]) + r" \\")
        if r.year == t[t.year > 0].year.max():
            rows.append(r"\midrule")
    (TAB / "sample.tex").write_text("\n".join(rows) + "\n")


def table_datasets(N: Numbers, grid: pd.DataFrame):
    cov = json.load(open(DATA_DIR / "panel" / "coverage.json"))
    nrows = json.load(open(RES / "universe.json"))["universe_rows"]
    g = grid[grid.target == "vs"]
    rows = []
    total_cols = 0
    for ds in ORDER:
        sub = g[g.dataset == ds]
        if sub.empty:
            continue
        cols = sub.column.unique()
        total_cols += len(cols)
        first = min(pd.to_datetime(sub["first"]).dropna())
        covshare = np.mean([sub[sub.column == c].n_obs.max() for c in cols]) / nrows
        n196 = (sub.t.abs() > 1.96).sum()
        # The controlled family leaves out the own-return columns, which the controls absorb.
        n196c = (sub[~sub.own_return.astype(bool)].t_ctrl.abs() > 1.96).sum()
        rows.append(" & ".join([NAMES[ds], str(len(cols)), f"{first:%b %Y}", f"{covshare * 100:.0f}",
                                str(len(sub)), str(n196), str(n196c)]) + r" \\")
    N["nColumns"] = str(total_cols)
    N["covMin"] = f"{min(float(r.split(' & ')[3]) for r in rows):.0f}"
    N["nTests"] = comma(total_cols * len(HS))
    (TAB / "datasets.tex").write_text("\n".join(rows) + "\n")
    return total_cols


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    N = Numbers()
    grid = pd.read_csv(RES / "grid_mt.csv") if (RES / "grid_mt.csv").exists() else pd.read_csv(RES / "grid.csv")
    table_sample(N)
    table_datasets(N, grid)
    import intraday_tables
    import results_tables
    results_tables.write(N, grid)
    intraday_tables.write(N)
    import robust_tables
    robust_tables.write(N)
    N.write()


if __name__ == "__main__":
    main()
