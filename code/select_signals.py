"""Choose the signals for the portfolios of Section V with first-half data only.

Rule, fixed before looking at the second half:
  1. For each column, use the volatility-scaled target (and, for the hedged portfolios, the
     BTC-hedged target) with controls, estimated on June 2020 to May 2023 (t_ctrl_A), at every
     horizon; keep the horizon with the largest |t_ctrl_A|.
  2. Keep columns with |t_ctrl_A| > 3.0, the hurdle of Harvey, Liu and Zhu (2016). Columns that
     are the bar's own return are left out: the controls absorb them by construction.
  3. Walk down the list in order of |t_ctrl_A| and drop any column whose signal has a correlation
     above 0.8 in absolute value, on June 2020 to May 2023, with a column already kept. Keep at
     most MAX_SIGNALS.
  4. The sign of each position is the sign of the first-half slope; the holding period is the
     chosen horizon.
Writes results/portfolio_spec.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results"
HURDLE = 3.0
MAX_SIGNALS = 5
MAX_CORR = 0.8


def choose(g: pd.DataFrame, corr: pd.DataFrame):
    g = g[~g.own_return.astype(bool)].dropna(subset=["t_ctrl_A"])
    best = g.loc[g.groupby(["dataset", "column"]).t_ctrl_A.apply(lambda s: s.abs().idxmax())]
    best = best.assign(abs_t=best.t_ctrl_A.abs()).sort_values("abs_t", ascending=False)
    cand = best[best.abs_t > HURDLE]
    relaxed = False
    if cand.empty:
        cand, relaxed = best.head(MAX_SIGNALS), True
    kept = []
    for _, r in cand.iterrows():
        key = f"{r.dataset}:{r.column}"
        if any(abs(corr.loc[key, f"{k['dataset']}:{k['column']}"]) > MAX_CORR
               for k in kept if key in corr.index):
            continue
        kept.append({"dataset": r.dataset, "column": r.column, "h": int(r.h),
                     "sign": float(np.sign(r.b_ctrl_A)), "t_ctrl_A": float(r.t_ctrl_A),
                     "b_ctrl_A": float(r.b_ctrl_A)})
        if len(kept) == MAX_SIGNALS:
            break
    return kept, int((best.abs_t > HURDLE).sum()), relaxed


def main():
    # Correlations among the signals on June 2020 to May 2023 only: the rule uses no later data.
    corr = pd.read_csv(RES / "corr_A.csv", index_col=0)
    # Unhedged portfolios: chosen on the volatility-scaled return.
    kept, npass, relaxed = choose(pd.read_csv(RES / "grid_mt.csv"), corr)
    # Hedged portfolios: chosen on the BTC-hedged return.
    kept_h, npass_h, relaxed_h = choose(pd.read_csv(RES / "grid_mt_res.csv"), corr)
    med = lambda ks: int(pd.Series([k["h"] for k in ks]).median()) if ks else 5
    spec = {"rule": __doc__.strip().splitlines()[2:13],
            "relaxed": relaxed, "n_passing_A": npass, "signals": kept, "composite_h": med(kept),
            "relaxed_hedged": relaxed_h, "n_passing_A_hedged": npass_h, "signals_hedged": kept_h,
            "composite_h_hedged": med(kept_h),
            "figure_columns": [{"dataset": k["dataset"], "column": k["column"]} for k in kept],
            "figure_strategies": [["composite", "Composite"], ["hedged:composite", "Composite, BTC-hedged"],
                                  ["reversal_1d", "One-day reversal"], ["momentum_20d", "Twenty-day momentum"]]}
    json.dump(spec, open(RES / "portfolio_spec.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in spec.items() if k != "rule"}, indent=1))


if __name__ == "__main__":
    main()
