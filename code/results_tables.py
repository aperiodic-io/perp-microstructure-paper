"""Results tables (III to VII), the appendix tables, and the numbers the results sections quote.
Called by tables.py."""
from __future__ import annotations

import json
from datetime import date
import os
from pathlib import Path

import numpy as np
import pandas as pd

from tables import (DATA_DIR, HS, NAMES, ORDER, RES, TAB, comma, f, ft, tt)
from tables import word as numword

CATALOG = Path(__file__).resolve().parent / "catalog_fields.json"   # field definitions from the catalog


def elasticities() -> pd.DataFrame:
    e = pd.read_csv(DATA_DIR / "panel" / "elasticity.csv")
    return e[["dataset", "column", "e_price", "e_dv"]]


def link_group(e: float) -> str:
    if not np.isfinite(e):
        return "n/a"
    if e >= 0.5:
        return "rises"
    if e <= -0.5:
        return "falls"
    return "neutral"


def two_rows(label: str, vals: list[tuple[float, float]], d=3, extra: str = "") -> list[str]:
    top = " & ".join([label, extra] + [f(b, d) for b, _ in vals]) + r" \\"
    bot = " & ".join(["", ""] + [ft(t) for _, t in vals]) + r" \\[2pt]"
    return [top, bot]


def table_mtest(N, mt):
    fams = {"Raw": mt["raw"], "Ctrl": mt["ctrl"], "DirRaw": mt["dir_raw"], "DirCtrl": mt["dir_ctrl"],
            "ResRaw": mt["res_raw"], "ResCtrl": mt["res_ctrl"]}
    N["mEff"] = f"{mt['m_eff_columns']:.0f}"
    N["nBoot"] = comma(mt["raw"]["B"])
    N["nTestsCtrl"] = comma(mt["ctrl"]["K"])
    for tag, d in fams.items():
        N[f"nSig{tag}"] = comma(d["n_abs_t_gt_196"])
        N[f"pctSig{tag}"] = f"{d['n_abs_t_gt_196'] / d['K'] * 100:.0f}"
        N[f"nExp{tag}"] = comma(d["expected_196"])
        N[f"nTwoFive{tag}"] = comma(d["n_abs_t_gt_258"])
        N[f"nThree{tag}"] = numword(d["n_abs_t_gt_3"])
        N[f"nHolm{tag}"] = numword(d["holm"])
        N[f"nBH{tag}"] = comma(d["bh"])
        N[f"nBY{tag}"] = comma(d["by"])
        N[f"nRW{tag}"] = numword(d["rw"])
        N[f"nBoot{tag}"] = comma(d["boot_max"])
        N[f"critBoot{tag}"] = f"{d['boot_max_crit']:.2f}"
        N[f"critBonf{tag}"] = f"{d['bonf_t']:.2f}"
        N[f"maxAbsT{tag}"] = f"{d['max_abs_t']:.2f}"
        N[f"cntNull{tag}"] = f"{d['count196_null_p95']:.0f}"
        N[f"cntP{tag}"] = f"{d['count196_pvalue']:.3f}"
    F = list(fams.values())

    def row(label, key, fmt=comma):
        return " & ".join([label] + [fmt(d[key]) for d in F]) + r" \\"
    rows = [
        row("Tests in the family", "K"),
        row(r"$|t| > 1.96$", "n_abs_t_gt_196"),
        row(r"\quad expected if the tests were independent", "expected_196", lambda x: f"{x:.0f}"),
        row(r"$|t| > 2.58$", "n_abs_t_gt_258"),
        row(r"\quad expected if the tests were independent", "expected_258", lambda x: f"{x:.0f}"),
        row(r"$|t| > 3.00$", "n_abs_t_gt_3"),
        row(r"Holm, 5\% family-wise error", "holm"),
        row(r"Benjamini and Hochberg, 5\% FDR", "bh"),
        row(r"Benjamini and Yekutieli, 5\% FDR", "by"),
        row(r"Bootstrap critical value for max $|t|$", "boot_max_crit", lambda x: f"{x:.2f}"),
        row(r"\quad rejections, single step", "boot_max"),
        row(r"\quad rejections, step-down", "rw"),
        row(r"Largest $|t|$", "max_abs_t", lambda x: f"{x:.2f}"),
        row(r"Count of $|t| > 1.96$, bootstrap 95th percentile", "count196_null_p95", lambda x: f"{x:.0f}"),
        row(r"\quad $p$-value of the observed count", "count196_pvalue", lambda x: f"{x:.3f}"),
    ]
    (TAB / "mtest.tex").write_text("\n".join(rows) + "\n")
    r, c = mt["raw"], mt["ctrl"]
    hrows = []
    for h in HS:
        a, b = r["by_horizon"][str(h)], c["by_horizon"][str(h)]
        hrows.append(" & ".join([f"{h}", comma(a["n196"]), f"{a['n196_null_p95']:.0f}", comma(a["bh"]), comma(a["rw"]),
                                 comma(b["n196"]), f"{b['n196_null_p95']:.0f}", comma(b["bh"]), comma(b["rw"])]) + r" \\")
    (TAB / "mtest_h.tex").write_text("\n".join(hrows) + "\n")
    # Horizons whose count of |t| > 1.96 exceeds the 95th percentile of its own null distribution.
    # The prose names exactly one; fail loudly if the results stop saying that.
    ex = sorted(int(h) for h, v in r["by_horizon"].items() if v["n196"] > v["n196_null_p95"])
    assert len(ex) == r["horizons_above_p95"] and ex, ex
    words = [numword(h) for h in ex]
    N["hAboveNull"] = (words[0] if len(words) == 1 else
                       ", ".join(w + "-" for w in words[:-1]) + " and " + words[-1]) + "-day"
    N["nHorAboveNull"] = numword(len(ex))
    N["pHorAboveNull"] = f"{r['horizons_above_p95_pvalue']:.2f}"


def table_link(N, grid, el):
    g = grid[grid.target == "vs"].merge(el, on=["dataset", "column"], how="left")
    g["grp"] = g.e_price.map(link_group)
    rows = []
    labels = {"falls": r"Falls ($e_P \le -0.5$)",
              "neutral": r"Neutral ($|e_P| < 0.5$)",
              "rises": r"Rises ($e_P \ge 0.5$)"}
    for k in ("falls", "neutral", "rises"):
        s = g[g.grp == k]
        ncol = s.drop_duplicates(["dataset", "column"])
        own = s[~s.own_return.astype(bool)]
        rows.append(" & ".join([labels[k], str(len(ncol)), f(ncol.e_price.mean(), 2), f(ncol.corr_zp.mean(), 2),
                                f"{(s.t.abs() > 1.96).mean() * 100:.0f}", f"{(own.t_ctrl.abs() > 1.96).mean() * 100:.0f}",
                                f"{s.t.abs().mean():.2f}", f"{own.t_ctrl.abs().mean():.2f}"]) + r" \\")
        N[f"nCols{k.capitalize()}"] = str(len(ncol))
        N[f"pctSigRaw{k.capitalize()}"] = f"{(s.t.abs() > 1.96).mean() * 100:.0f}"
        N[f"pctSigCtrl{k.capitalize()}"] = f"{(own.t_ctrl.abs() > 1.96).mean() * 100:.0f}"
        N[f"corrZp{k.capitalize()}"] = f(ncol.corr_zp.mean(), 2).replace("$-$", "-")
    (TAB / "link.tex").write_text("\n".join(rows) + "\n")
    # Correlation, across columns, between the column's link to the price z-score and its t-stat.
    for h, word in ((1, "One"), (5, "Five"), (20, "Twenty")):
        s = g[(g.h == h)].dropna(subset=["corr_zp", "t"])
        N[f"corrLinkT{word}"] = f"{np.corrcoef(s.corr_zp, s.t)[0, 1]:.2f}"
        s2 = s.dropna(subset=["t_ctrl"])
        s2 = s2[~s2.own_return.astype(bool)]
        N[f"corrLinkTCtrl{word}"] = f"{np.corrcoef(s2.corr_zp, s2.t_ctrl)[0, 1]:.2f}"


def table_top(N, grid, el, n=8):
    """Columns with the largest controlled |t| (any horizon) for the BTC-hedged return."""
    grid = pd.read_csv(RES / "grid_mt_res.csv")
    g = grid[~grid.own_return.astype(bool)].merge(el, on=["dataset", "column"], how="left")
    best = g.groupby(["dataset", "column"]).t_ctrl.apply(lambda s: s.abs().max()).sort_values(ascending=False)
    top = best.head(n).index.tolist()
    out = {"A": [], "B": []}
    for ds, col in top:
        s = g[(g.dataset == ds) & (g.column == col)].set_index("h").reindex(HS)
        lab = tt(col)
        ep = f(s.e_price.iloc[0], 2)
        out["A"] += two_rows(lab, [(s.loc[h, "b"], s.loc[h, "t"]) for h in HS], extra=ep)
        out["B"] += two_rows(lab, [(s.loc[h, "b_ctrl"], s.loc[h, "t_ctrl"]) for h in HS], extra=ep)
    (TAB / "top.tex").write_text(
        r"\multicolumn{8}{l}{\textit{Panel A. Without controls}}\\[2pt]" + "\n" + "\n".join(out["A"]) + "\n" +
        r"\midrule" + "\n" + r"\multicolumn{8}{l}{\textit{Panel B. With controls}}\\[2pt]" + "\n" +
        "\n".join(out["B"]) + "\n")
    rw = g[g.get("rw_c", pd.Series(False, index=g.index)).fillna(False).astype(bool)]
    N["nRWCols"] = str(rw.drop_duplicates(["dataset", "column"]).shape[0])
    return top


def table_robust(N, grid, spec):
    full = pd.read_csv(RES / "grid.csv")
    g = full.set_index(["dataset", "column", "target", "h"])
    out = []
    for key, tgt, other, title in (("signals", "vs", "res", "Panel A. Chosen on the volatility-scaled return"),
                                   ("signals_hedged", "res", "vs", "Panel B. Chosen on the BTC-hedged return")):
        out.append(r"\multicolumn{8}{l}{\textit{" + title + r"}}\\[2pt]")
        for k in spec[key]:
            ds, col, h = k["dataset"], k["column"], k["h"]
            a = g.loc[(ds, col, tgt, h)]
            di = g.loc[(ds, col, "dir", h)]
            o = g.loc[(ds, col, other, h)]
            vals = [(a.b_ctrl, a.t_ctrl), (a.b_ctrl_A, a.t_ctrl_A), (a.b_ctrl_B, a.t_ctrl_B),
                    (a.b, a.t), (di.b, di.t), (o.b, o.t)]
            out.append(" & ".join([tt(col), str(h)] + [f(b) for b, _ in vals]) + r" \\")
            out.append(" & ".join(["", ""] + [ft(t) for _, t in vals]) + r" \\[2pt]")
        out.append(r"\midrule")
    (TAB / "robust.tex").write_text("\n".join(out[:-1]) + "\n")
    N["nSelectHedged"] = numword(len(spec["signals_hedged"]))
    N["nPassAHedged"] = numword(spec["n_passing_A_hedged"])


def table_portfolios(N, spec):
    p = pd.read_csv(RES / "portfolios.csv")
    names = {s: s for s in p.strategy.unique()}
    for k in spec["signals"]:
        names[f"{k['dataset']}:{k['column']}:{k['h']}"] = tt(k["column"]) + f" ({k['h']}d)"
    for k in spec["signals_hedged"]:
        names[f"hedged:{k['dataset']}:{k['column']}:{k['h']}"] = tt(k["column"]) + f" ({k['h']}d)"
    names["composite"] = "Composite"
    names["hedged:composite"] = "Composite"
    names["reversal_1d"] = "One-day reversal"
    names["momentum_20d"] = "Twenty-day momentum"
    order = ([f"{k['dataset']}:{k['column']}:{k['h']}" for k in spec["signals"]] + ["composite"] +
             [f"hedged:{k['dataset']}:{k['column']}:{k['h']}" for k in spec["signals_hedged"]] +
             ["hedged:composite", "reversal_1d", "momentum_20d"])
    groups = [("Unhedged", [f"{k['dataset']}:{k['column']}:{k['h']}" for k in spec["signals"]] + ["composite"]),
              ("BTC-hedged", [f"hedged:{k['dataset']}:{k['column']}:{k['h']}" for k in spec["signals_hedged"]] +
               ["hedged:composite"]),
              ("Price-based", ["reversal_1d", "momentum_20d"])]
    blocks = []
    for per, title in (("A", "Panel A. June 2020 to May 2023 (selection period)"),
                       ("B", "Panel B. June 2023 to November 2026 (evaluation period)")):
        blocks.append(r"\multicolumn{8}{l}{\textit{" + title + r"}}\\[2pt]")
        for gname, members in groups:
            blocks.append(r"\quad\textit{" + gname + r"}\\")
            for s_ in members:
                r = p[(p.strategy == s_) & (p.period == per)]
                if r.empty:
                    continue
                r = r.iloc[0]
                nums = [f"{r.mean_ann * 100:.1f}", f"{r.vol_ann * 100:.1f}", f"{r.sharpe:.2f}", f"{r.t_nw:.2f}",
                        f"{r.turnover * 100:.1f}", f"{r.breakeven_bps:.1f}", f"{r.sharpe_net5:.2f}"]
                blocks.append(" & ".join([r"\quad " + names[s_]] + [x.replace("-", "$-$") for x in nums]) + r" \\")
        blocks.append(r"\midrule")
    blocks = blocks[:-1]
    (TAB / "portfolios.tex").write_text("\n".join(blocks) + "\n")
    for cname, ctag in (("composite", "comp"), ("hedged:composite", "hcomp")):
        cc = p[(p.strategy == cname)].set_index("period")
        for per in ("A", "B"):
            if per in cc.index:
                c = cc.loc[per]
                N[f"{ctag}SR{per}"] = f"{c.sharpe:.2f}".replace("-", "$-$")
                N[f"{ctag}TT{per}"] = f"{c.t_nw:.2f}".replace("-", "$-$")
                N[f"{ctag}BEven{per}"] = f"{c.breakeven_bps:.1f}".replace("-", "$-$")
                N[f"{ctag}NetSR{per}"] = f"{c.sharpe_net5:.2f}".replace("-", "$-$")
                N[f"{ctag}Ret{per}"] = f"{c.mean_ann * 100:.1f}".replace("-", "$-$")
                N[f"{ctag}AlphaT{per}"] = f"{c.alpha_t:.2f}".replace("-", "$-$")
                N[f"{ctag}Vol{per}"] = f"{c.vol_ann * 100:.1f}"
                # Standard error of an annualized Sharpe ratio estimated from T years of iid returns,
                # sqrt((1 + SR^2 / 2) / T) (Lo, 2002).
                yrs = (date(2026, 11, 30) - date(2023, 6, 1)).days / 365.25 if per == "B" else \
                      (date(2023, 5, 31) - date(2020, 6, 1)).days / 365.25
                N[f"{ctag}SRse{per}"] = f"{np.sqrt((1 + c.sharpe ** 2 / 2) / yrs):.2f}"
    comp = p[(p.strategy == "composite")].set_index("period")
    for per in ("A", "B", "full"):
        if per in comp.index:
            c = comp.loc[per]
            N[f"compSharpe{per}"] = f"{c.sharpe:.2f}"
            N[f"compT{per}"] = f"{c.t_nw:.2f}"
            N[f"compBE{per}"] = f"{c.breakeven_bps:.1f}"
            N[f"compNet{per}"] = f"{c.sharpe_net5:.2f}"
            N[f"compTurn{per}"] = f"{c.turnover * 100:.0f}"
    for s_, tag in ((order[0], "First"), ("reversal_1d", "Rev"), ("momentum_20d", "Mom")):
        for per in ("A", "B"):
            r = p[(p.strategy == s_) & (p.period == per)]
            if not r.empty:
                r = r.iloc[0]
                N[f"port{tag}Sharpe{per}"] = f"{r.sharpe:.2f}".replace("-", "$-$")
                N[f"port{tag}T{per}"] = f"{r.t_nw:.2f}".replace("-", "$-$")
                N[f"port{tag}BE{per}"] = f"{r.breakeven_bps:.1f}".replace("-", "$-$")
                N[f"port{tag}Net{per}"] = f"{r.sharpe_net5:.2f}".replace("-", "$-$")
    spec = json.load(open(RES / "portfolio_spec.json"))
    # The hedged components one at a time, in the second half.
    comps = [f"hedged:{k['dataset']}:{k['column']}:{k['h']}" for k in spec["signals_hedged"]]
    cb = p[p.strategy.isin(comps) & (p.period == "B")]
    N["hcompMaxCompT"] = f"{cb.t_nw.abs().max():.2f}"
    N["hcompNComp"] = numword(len(cb))
    N["compH"] = numword(spec["composite_h"])
    N["hcompH"] = numword(spec["composite_h_hedged"])
    for per in ("A", "B"):
        c = comp.loc[per]
        N[f"compMean{per}"] = f"{c.mean_ann * 100:.1f}"
        N[f"compFund{per}"] = f"{c.funding_ann * 100:.1f}".replace("-", "$-$")
    # Alphas against the price-based strategies, for the text.
    al = []
    for s in [o for o in order if o not in ("reversal_1d", "momentum_20d")]:
        r = p[(p.strategy == s) & (p.period == "B")]
        if not r.empty:
            r = r.iloc[0]
            nums = [f"{r.alpha_ann * 100:.1f}", f"{r.alpha_t:.2f}", f"{r.beta_rev:.2f}", f"{r.beta_mom:.2f}",
                    f"{r.funding_ann * 100:.1f}"]
            al.append(" & ".join([names[s]] + [x.replace("-", "$-$") for x in nums]) + r" \\")
    (TAB / "alphas.tex").write_text("\n".join(al) + "\n")


# Definitions corrected where the data contradict the catalog's wording: the elasticity to the price
# (near 0 for dollars, near -1 for coins, near +1 for the smallest trade in dollars, which is the lot
# size times the price) and, for open_interest_notional, a direct check (it equals open interest
# times the mark price to within 0.001 percent).
CORRECTED = {
    ("flow", "taker_buy_volume"): "Total buy-side traded notional in the interval",
    ("flow", "taker_sell_volume"): "Total sell-side traded notional in the interval",
    ("trade_size", "volume"): "Total traded notional in the interval",
    ("trade_size", "small_order_percentage"): "Share of traded notional in small trades",
    ("trade_size", "medium_order_percentage"): "Share of traded notional in medium trades",
    ("trade_size", "large_order_percentage"): "Share of traded notional in large trades",
    ("trade_size", "trade_amount_mean"): "Average trade size, in dollars",
    ("trade_size", "trade_amount_median"): "Median trade size, in dollars",
    ("trade_size", "trade_amount_std"): "Standard deviation of trade size, in dollars",
    ("trade_size", "trade_amount_variance"): "Variance of trade size, in dollars",
    ("trade_size", "trade_amount_skewness"): "Skewness of the distribution of trade size in dollars",
    ("trade_size", "trade_amount_kurtosis"): "Kurtosis of the distribution of trade size in dollars",
    ("trade_size", "trade_amount_min"): "Smallest trade in the interval, in dollars",
    ("trade_size", "trade_amount_max"): "Largest trade in the interval, in dollars",
    ("trade_size", "trade_amount_range_ratio"): "Largest trade divided by smallest trade, in dollars",
    ("trade_size", "trade_amount_cv"): "Coefficient of variation of trade size in dollars",
    ("open_interest", "open_interest_notional"): "Last open interest in dollars (open interest times the mark price)",
}
for _ds, _c in [("flow", f"taker_{s}_{z}_order_percentage") for s in ("buy", "sell") for z in ("small", "medium", "large")]:
    CORRECTED[(_ds, _c)] = (f"Share of {_c.split('_')[1]}-side traded notional in "
                            f"{_c.split('_')[2]} trades")


def appendix_columns(N, grid, el):
    cat = json.load(open(CATALOG))["datasets"]
    desc = {(d["id"], fld["name"]): fld.get("description", "") for d in cat for fld in d["fields"]}
    g = grid[(grid.target == "vs") & (grid.h == 1)].merge(el, on=["dataset", "column"], how="left")
    lines = [r"\begin{singlespace}\footnotesize",
             r"\begin{longtable}{@{}p{1.55in}p{3.85in}r@{}}",
             r"\caption{Signal Columns}\label{tab:columns}\\",
             r"\multicolumn{3}{p{6.3in}}{\small This table lists the columns tested, grouped by dataset, with the "
             r"definition from the \textit{Aperiodic} catalog and the within-contract elasticity $e_P$ of the column to "
             r"the price, holding dollar volume fixed (equation (\ref{eq:elast})). A dagger marks a definition that we "
             r"have corrected because the data contradict the catalog's wording (Appendix A).}\\[4pt]",
             r"\toprule Column & Definition & $e_P$ \\ \midrule \endfirsthead",
             r"\toprule Column & Definition & $e_P$ \\ \midrule \endhead",
             r"\bottomrule \endfoot"]
    for ds in ORDER:
        s = g[g.dataset == ds]
        if s.empty:
            continue
        lines.append(r"\multicolumn{3}{l}{\textit{" + NAMES[ds] + r"}}\\")
        for _, r in s.iterrows():
            d = desc.get((ds, r.column), "").replace("%", r"\%").replace("$", r"\$").replace("_", r"\_")
            if (ds, r.column) in CORRECTED:
                d = CORRECTED[(ds, r.column)] + r"$^\dagger$"
            lines.append(f"{tt(r.column)} & {d} & {f(r.e_price, 2)} \\\\")
    lines += [r"\end{longtable}", r"\end{singlespace}"]
    (TAB / "appendix_columns.tex").write_text("\n".join(lines) + "\n")


def appendix_grid(N, grid):
    g = grid[grid.target == "vs"]
    lines = [r"\begin{singlespace}\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\begin{longtable}{@{}lrrrrrr@{}}",
             r"\caption{Pooled Slopes for Every Column}\label{tab:grid}\\",
             r"\multicolumn{7}{p{6.3in}}{\small This table reports the slope $b_h$ of regression (\ref{eq:reg}) of the "
             r"volatility-scaled forward return on the trailing z-score of each column, with contract fixed effects, "
             r"on universe contract-days from June 2020 to November 2026, at horizons of 1, 5 and 20 days, without and with "
             r"the controls of Section II.C. Driscoll and Kraay (1998) $t$-statistics are in parentheses.}\\[4pt]",
             r"\toprule & \multicolumn{3}{c}{Without controls} & \multicolumn{3}{c}{With controls} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7} Column & 1 day & 5 days & 20 days & 1 day & 5 days & 20 days \\ \midrule \endfirsthead",
             r"\toprule Column & 1 day & 5 days & 20 days & 1 day & 5 days & 20 days \\ \midrule \endhead",
             r"\bottomrule \endfoot"]
    for ds in ORDER:
        s = g[g.dataset == ds]
        if s.empty:
            continue
        lines.append(r"\multicolumn{7}{l}{\textit{" + NAMES[ds] + r"}}\\")
        for col in s.column.unique():
            c = s[s.column == col].set_index("h")
            vals = [(c.b.get(h), c.t.get(h)) for h in (1, 5, 20)] + [(c.b_ctrl.get(h), c.t_ctrl.get(h)) for h in (1, 5, 20)]
            lines.append(" & ".join([tt(col)] + [f(b) for b, _ in vals]) + r" \\")
            lines.append(" & ".join([""] + [ft(t) for _, t in vals]) + r" \\[1pt]")
    lines += [r"\end{longtable}", r"\end{singlespace}"]
    (TAB / "appendix_grid.tex").write_text("\n".join(lines) + "\n")


def robustness_windows(N):
    """Counts for the 20- and 120-day signal windows (full sample)."""
    for w, word in ((20, "Twenty"), (120, "OneTwenty")):
        p = RES / f"z{w}" / "grid.csv"
        if not p.exists():
            continue
        g = pd.read_csv(p)
        for tgt, tw in (("vs", ""), ("dir", "Dir"), ("res", "Res")):
            x = g[g.target == tgt]
            own = x[~x.own_return.astype(bool)]
            N[f"nSigRaw{tw}Z{word}"] = comma((x.t.abs() > 1.96).sum())
            N[f"nSigCtrl{tw}Z{word}"] = comma((own.t_ctrl.abs() > 1.96).sum())
            N[f"maxTRaw{tw}Z{word}"] = f"{x.t.abs().max():.2f}"
            N[f"maxTCtrl{tw}Z{word}"] = f"{own.t_ctrl.abs().max():.2f}"
        rr = g[(g.target == "res") & (g.dataset == "run_structure") & (g.column == "sell_run_max_len")].set_index("h")
        N[f"sellRunTcZ{word}"] = f"{rr.t_ctrl.abs().min():.2f}--{rr.t_ctrl.abs().max():.2f}"


EXAMPLES = {  # macro tag: (dataset, column)
    "Lot": ("trade_size", "trade_amount_min"),
    "Tick": ("l1_liquidity", "spread_bps"),
    "Basis": ("basis", "basis_mean"),
    "BasisBps": ("basis", "basis_bps"),
    "Mark": ("basis", "mark_price_spread_mean"),
    "OiN": ("open_interest", "open_interest_notional"),
    "Ret": ("derivative_price", "last_price_pct_change"),
    "Depth": ("l2_liquidity", "bid_agg_25"),
    "Fund": ("funding", "funding_rate"),
}


def example_numbers(N, grid, el):
    g = grid[grid.target == "vs"].set_index(["dataset", "column", "h"])
    e = el.set_index(["dataset", "column"])
    word = {1: "One", 5: "Five", 20: "Twenty"}
    for tag, (ds, col) in EXAMPLES.items():
        if (ds, col) in e.index:
            N[f"eP{tag}"] = f"{e.loc[(ds, col), 'e_price']:.2f}"
        for h in (1, 5, 20):
            if (ds, col, h) not in g.index:
                continue
            r = g.loc[(ds, col, h)]
            N[f"b{tag}{word[h]}"] = f"{r.b:.3f}"
            N[f"t{tag}{word[h]}"] = f"{r.t:.2f}"
            if np.isfinite(r.get("b_ctrl", np.nan)):
                N[f"bc{tag}{word[h]}"] = f"{r.b_ctrl:.3f}"
                N[f"tc{tag}{word[h]}"] = f"{r.t_ctrl:.2f}"
            if h == 1:
                N[f"cz{tag}"] = f"{r.corr_zp:.2f}"
    cols = grid.drop_duplicates(["dataset", "column"])
    if "rho1" in cols:
        N["rhoMedian"] = f"{cols.rho1.median():.2f}"
        N["rhoMax"] = f"{cols.rho1.max():.2f}"


def halves_and_price(N, grid):
    g = grid[grid.target == "vs"]
    own = g[~g.own_return.astype(bool)]
    N["corrHalvesRaw"] = f"{g[['t_A', 't_B']].corr().iloc[0, 1]:.2f}"
    N["corrHalvesCtrl"] = f"{own[['t_ctrl_A', 't_ctrl_B']].corr().iloc[0, 1]:.2f}"
    a = g[g.t_A.abs() > 1.96]
    N["nSigARaw"] = comma(len(a))
    N["pctSameSignRaw"] = f"{(np.sign(a.t_A) == np.sign(a.t_B)).mean() * 100:.0f}"
    N["pctSigBRaw"] = f"{((np.sign(a.t_A) == np.sign(a.t_B)) & (a.t_B.abs() > 1.96)).mean() * 100:.0f}"
    ac = own[own.t_ctrl_A.abs() > 1.96]
    N["nSigACtrl"] = comma(len(ac))
    N["pctSameSignCtrl"] = f"{(np.sign(ac.t_ctrl_A) == np.sign(ac.t_ctrl_B)).mean() * 100:.0f}"
    N["pctSigBCtrl"] = f"{((np.sign(ac.t_ctrl_A) == np.sign(ac.t_ctrl_B)) & (ac.t_ctrl_B.abs() > 1.96)).mean() * 100:.0f}"
    N["corrICb"] = f"{g[['ic', 'b']].corr().iloc[0, 1]:.2f}"
    N["maxAbsB"] = f"{g.b.abs().max():.3f}"
    N["medAbsB"] = f"{g.b.abs().median():.3f}"
    N["maxTCtrl"] = f"{own.t_ctrl.abs().max():.2f}"
    top = own.loc[own.t_ctrl.abs().idxmax()]
    N["maxTCtrlCol"] = tt(top.column)
    N["maxTCtrlH"] = str(int(top.h))
    full = pd.read_csv(RES / "grid.csv")
    for tgt, word in (("dir", "Dir"), ("res", "Res")):
        x = full[full.target == tgt]
        N[f"nSig{word}"] = comma((x.t.abs() > 1.96).sum())
        x2 = x[~x.own_return.astype(bool)]
        if "t_ctrl" in x2 and x2.t_ctrl.notna().any():
            N[f"nSigCtrl{word}"] = comma((x2.t_ctrl.abs() > 1.96).sum())
    ps = pd.read_csv(RES / "price_signals.csv").set_index(["signal", "h"])
    word = {1: "One", 5: "Five", 20: "Twenty"}
    for sig, tag in (("c_r1", "Rone"), ("c_r5", "Rfive"), ("c_r20", "Rtwenty"), ("c_r60", "Rsixty"), ("c_zp", "Zp"),
                     ("c_zdv", "Zdv"), ("c_zvol", "Zvol")):
        for h in (1, 5, 20):
            r = ps.loc[(sig, h)]
            N[f"ps{tag}{word[h]}"] = f"{r.b:.3f}"
            N[f"pst{tag}{word[h]}"] = f"{r.t:.2f}"
    pr = []
    for sig, lab in (("c_r1", "Return, past 1 day"), ("c_r5", "Return, past 5 days"), ("c_r20", "Return, past 20 days"),
                     ("c_r60", "Return, past 60 days"), ("c_zp", "Price z-score"), ("c_zdv", "Dollar volume z-score"),
                     ("c_zvol", "Volatility z-score")):
        vals = [(ps.loc[(sig, h)].b, ps.loc[(sig, h)].t) for h in HS]
        pr += [" & ".join([lab] + [f(b) for b, _ in vals]) + r" \\",
               " & ".join([""] + [ft(t) for _, t in vals]) + r" \\[2pt]"]
    (TAB / "price_signals.tex").write_text("\n".join(pr) + "\n")


def published(N, grid):
    """Our mean directional IC against the grid published at aperiodic.io/research (1d bars)."""
    p = RES / "published_grid_2026-12-02.csv"
    if not p.exists():
        return
    web = pd.read_csv(p)
    w = web[(web.interval == "1d") & (web.target == "dir") & (web.period == "full")].copy()
    w["h"] = w.horizon.str.replace("d", "").astype(int)
    w = w.rename(columns={"metric": "dataset", "ic": "ic_web"})
    full = pd.read_csv(RES / "grid.csv")
    d = full[full.target == "dir"].merge(w[["dataset", "column", "h", "ic_web"]], on=["dataset", "column", "h"])
    N["nWebMatched"] = comma(len(d))
    N["corrWeb"] = f"{d[['ic', 'ic_web']].corr().iloc[0, 1]:.2f}"
    N["madWeb"] = f"{(d.ic - d.ic_web).abs().median():.3f}"
    # Naive versus Driscoll-Kraay t-statistics, directional target.
    x = full[(full.target == "dir")].dropna(subset=["t_naive", "t"])
    N["nNaiveSig"] = comma((x.t_naive.abs() > 1.96).sum())
    N["nDirTests"] = comma(len(x))
    N["ratioNaiveDK"] = numword((x.t_naive.abs() / x.t.abs()).median())
    r = x[(x.dataset == "derivative_price") & (x.column == "last_price_pct_change") & (x.h == 1)]
    if not r.empty:
        r = r.iloc[0]
        N["icRetDir"] = f"{r.ic:.3f}".replace("-", "$-$")
        N["tNaiveRetDir"] = f"{r.t_naive:.1f}".replace("-", "$-$")
        N["tDKRetDir"] = f"{r.t:.2f}".replace("-", "$-$")
        N["nRetDir"] = str(int(r.n_contracts))


def table_naive(N, n=10):
    """The columns with the largest mean directional IC, as the published grid ranks them, with
    the t-statistic that treats contracts as independent and the Driscoll-Kraay one."""
    full = pd.read_csv(RES / "grid.csv")
    x = full[(full.target == "dir") & ~full.own_return.astype(bool)].dropna(subset=["ic"])
    best = x.loc[x.groupby(["dataset", "column"]).ic.apply(lambda s: s.abs().idxmax())]
    best = best.reindex(best.ic.abs().sort_values(ascending=False).index).head(n)
    rows = []
    for _, r in best.iterrows():
        rows.append(" & ".join([tt(r.column), str(int(r.h)), f(r.ic), str(int(r.n_contracts)),
                                f"{r.t_naive:.1f}".replace("-", "$-$"), f(r.b), f"{r.t:.2f}".replace("-", "$-$")]) + r" \\")
    (TAB / "naive.tex").write_text("\n".join(rows) + "\n")
    N["naiveMin"] = f"{best.t_naive.abs().min():.0f}"
    N["naiveMax"] = f"{best.t_naive.abs().max():.0f}"
    N["dkMin"] = f"{best.t.abs().min():.1f}"
    N["dkMax"] = f"{best.t.abs().max():.1f}"


def calibration(N):
    p = RES / "calibration.json"
    if not p.exists():
        return
    c = json.load(open(p))
    sizes = [v["size_5pct"] for k, v in c.items() if isinstance(v, dict)]
    N["calReps"] = comma(c["reps"])
    N["calRho"] = f"{c['rho']:.2f}"
    N["calSizeMin"] = f"{min(sizes) * 100:.1f}"
    N["calSizeMax"] = f"{max(sizes) * 100:.1f}"
    N["calSizeOneInd"] = f"{c['c0.0_h1']['size_5pct'] * 100:.1f}"
    N["calSizeTwentyInd"] = f"{c['c0.0_h20']['size_5pct'] * 100:.1f}"


RES_EXAMPLES = {"SellRun": ("run_structure", "sell_run_max_len"), "BuyRun": ("run_structure", "buy_run_max_len"),
                "OI": ("open_interest", "open_interest"), "BasisM": ("basis", "basis_mean"),
                "MarkM": ("basis", "mark_price_spread_mean"), "DDepth": ("l1_liquidity", "total_dollar_depth_avg")}


def hedged_numbers(N):
    r = pd.read_csv(RES / "grid_mt_res.csv").set_index(["dataset", "column", "h"])
    d = pd.read_csv(RES / "grid_mt_dir.csv").set_index(["dataset", "column", "h"])
    word = {1: "One", 3: "Three", 5: "Five", 10: "Ten", 20: "Twenty"}
    for tag, (ds, col) in RES_EXAMPLES.items():
        for h, w in word.items():
            if (ds, col, h) not in r.index:
                continue
            x = r.loc[(ds, col, h)]
            for k, v in (("t", x.t), ("tc", x.t_ctrl), ("tcA", x.t_ctrl_A), ("tcB", x.t_ctrl_B)):
                N[f"res{k}{tag}{w}"] = f"{v:.2f}".replace("-", "$-$")
            N[f"resbc{tag}{w}"] = f"{x.b_ctrl:.3f}".replace("-", "$-$")
            y = d.loc[(ds, col, h)]
            for k, v in (("dirtc", y.t_ctrl), ("dirtcA", y.t_ctrl_A), ("dirtcB", y.t_ctrl_B), ("dirt", y.t)):
                N[f"{k}{tag}{w}"] = f"{v:.2f}".replace("-", "$-$")
    el = pd.read_csv(DATA_DIR / "panel" / "elasticity.csv").set_index(["dataset", "column"])
    N["eDvRun"] = f"{el.loc[('run_structure', 'sell_run_max_len'), 'e_dv']:.2f}"
    surv = r[r.rw_c.fillna(False).astype(bool)].reset_index()
    N["nRWResCtrlCols"] = numword(surv.drop_duplicates(["dataset", "column"]).shape[0])
    bh = r[r.bh_c.fillna(False).astype(bool)].reset_index()
    N["nBHResCtrlCols"] = numword(bh.drop_duplicates(["dataset", "column"]).shape[0])


def write(N, grid):
    calibration(N)
    hedged_numbers(N)
    robustness_windows(N)
    table_naive(N)
    published(N, grid)
    halves_and_price(N, grid)
    mt = json.load(open(RES / "mtest.json"))
    el = elasticities()
    example_numbers(N, grid, el)
    table_mtest(N, mt)
    table_link(N, grid, el)
    table_top(N, grid, el)
    spec = json.load(open(RES / "portfolio_spec.json"))
    N["nSelect"] = numword(len(spec["signals"]))
    N["nPassA"] = numword(spec["n_passing_A"])
    table_robust(N, grid, spec)
    if (RES / "portfolios.csv").exists():
        table_portfolios(N, spec)
    appendix_columns(N, grid, el)
    appendix_grid(N, grid)
