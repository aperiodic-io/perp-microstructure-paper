"""Tables, figure and numbers for the intraday results (five-minute and hourly bars).
Called by tables.py after results_tables.py."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from intraday import CONFIG
from tables import RES, TAB, comma, f, ft, tt
from tables import word as numword

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper" / "figures"
TAG = {"5m": "Five", "1h": "Hour"}
HLAB = {"5m": {1: "5m", 3: "15m", 6: "30m", 12: "1h", 24: "2h"},
        "1h": {1: "1h", 2: "2h", 4: "4h", 8: "8h", 12: "12h", 24: "24h"},
        "1d": {1: "1d", 2: "2d", 3: "3d", 5: "5d", 10: "10d", 20: "20d"}}
MINUTES = {"5m": 5, "1h": 60, "1d": 1440}


def _load(iv):
    d = RES if iv == "1d" else RES / iv
    return (pd.read_csv(d / "grid_mt.csv"), pd.read_csv(d / "grid_mt_res.csv"),
            json.load(open(d / "mtest.json")))


def numbers(N):
    for iv, tag in TAG.items():
        s = json.load(open(RES / iv / "sample.json"))
        N[f"contracts{tag}"] = comma(s["contracts"])
        N[f"rows{tag}"] = f"{s['rows'] / 1e6:.1f}"
        N[f"bars{tag}"] = comma(s["bars"])
        N[f"days{tag}"] = comma(s["days"])
        N[f"sigmaBp{tag}"] = f"{s['sigma_median'] * 1e4:.0f}"
        g, r, mt = _load(iv)
        for fam, key in (("Raw", "raw"), ("Ctrl", "ctrl"), ("ResRaw", "res_raw"), ("ResCtrl", "res_ctrl"),
                         ("DirRaw", "dir_raw"), ("DirCtrl", "dir_ctrl")):
            d = mt[key]
            N[f"nTests{fam}{tag}"] = comma(d["K"])
            N[f"nSig{fam}{tag}"] = comma(d["n_abs_t_gt_196"])
            N[f"pctSig{fam}{tag}"] = f"{d['n_abs_t_gt_196'] / d['K'] * 100:.0f}"
            N[f"nThree{fam}{tag}"] = comma(d["n_abs_t_gt_3"])
            N[f"nRW{fam}{tag}"] = numword(d["rw"])
            N[f"nHolm{fam}{tag}"] = numword(d["holm"])
            N[f"nBH{fam}{tag}"] = numword(d["bh"])
            N[f"crit{fam}{tag}"] = f"{d['boot_max_crit']:.2f}"
            N[f"maxT{fam}{tag}"] = f"{d['max_abs_t']:.1f}"
            N[f"cntP{fam}{tag}"] = f"{d['count196_pvalue']:.3f}"
            N[f"tsdMed{fam}{tag}"] = f"{d['tstar_sd_median']:.2f}"
            N[f"tsdMax{fam}{tag}"] = f"{d['tstar_sd_max']:.1f}"
            N[f"nSigLForty{fam}{tag}"] = comma(d["n196_L40"])
            N[f"maxTLForty{fam}{tag}"] = f"{d['max_abs_t_L40']:.1f}"
            # With 1,000 bootstrap samples, a p-value of zero means below 0.001.
            N[f"cntPText{fam}{tag}"] = ("$p < 0.001$" if d["count196_pvalue"] < 0.001
                                        else f"$p = {d['count196_pvalue']:.3f}$")
        # Distinct columns among the step-down survivors.
        for fam, col, df in (("Raw", "rw", g), ("Ctrl", "rw_c", g), ("ResCtrl", "rw_c", r)):
            sv = df[df[col].fillna(False).astype(bool)] if col in df else df.iloc[0:0]
            N[f"nRWCols{fam}{tag}"] = numword(sv.drop_duplicates(["dataset", "column"]).shape[0])
            N[f"nRWDatasets{fam}{tag}"] = numword(sv.dataset.nunique())
        # Halves: share of first-half survivors (|t| > 3) with the same sign and |t| > 3 in the second.
        a = g[g.t_A.abs() > 3]
        N[f"nThreeA{tag}"] = comma(len(a))
        N[f"pctSameB{tag}"] = f"{((np.sign(a.t_A) == np.sign(a.t_B))).mean() * 100:.0f}" if len(a) else "0"
        N[f"pctThreeB{tag}"] = f"{((np.sign(a.t_A) == np.sign(a.t_B)) & (a.t_B.abs() > 3)).mean() * 100:.0f}" if len(a) else "0"
        N[f"corrHalves{tag}"] = f"{g[['t_A', 't_B']].corr().iloc[0, 1]:.2f}"
        hs = sorted(g.h.unique())
        rwh = g[g.rw.fillna(False).astype(bool)].groupby("h").size()
        N[f"rwFirst{tag}"] = comma(rwh.get(hs[0], 0))
        N[f"rwLast{tag}"] = comma(rwh.get(hs[-1], 0))
        # Horizon of the last step-down survivor of the open-interest change, with controls.
        oi = g[(g.column == "open_interest_pct_change") & g.rw_c.fillna(False).astype(bool)]
        sig = s["sigma_median"]
        if len(oi):
            # Predicted move over the longest horizon at which the open-interest change survives with
            # controls: |b_h| times the median one-bar volatility times sqrt(h), in basis points.
            r_ = oi.loc[oi.h.idxmax()]
            N[f"bpOIChgSurv{tag}"] = f"{abs(r_.b) * sig * np.sqrt(r_.h) * 1e4:.1f}"
            N[f"tOIChgSurv{tag}"] = f"{r_.t:.1f}".replace("-", "$-$")
            mins = int(oi.h.max()) * MINUTES[iv]
            N[f"oiLastH{tag}"] = f"{mins // 60} hours" if mins >= 120 else (f"{mins} minutes" if mins < 60 else "1 hour")
        else:
            N[f"oiLastH{tag}"] = "none"
        x = g.set_index(["dataset", "column", "h"])
        for key, (ds, col) in (("Flow", ("flow", "volume_delta_notional")), ("Run", ("run_structure", "run_imbalance")),
                               ("Imb", ("l1_imbalance", "imbalance")), ("ImbFive", ("l2_imbalance", "imbalance_ratio_5")),
                               ("ImbAvg", ("l1_imbalance", "imbalance_avg")),
                               ("ImbFiveAvg", ("l2_imbalance", "imbalance_ratio_5_avg")),
                               ("OIChg", ("open_interest", "open_interest_pct_change")),
                               ("Premium", ("basis", "mark_price_spread_bps"))):
            for hh, w in ((hs[0], "First"), (hs[-1], "Last")):
                if (ds, col, hh) in x.index:
                    r_ = x.loc[(ds, col, hh)]
                    N[f"t{key}{w}{tag}"] = f"{r_.t:.1f}".replace("-", "$-$")
                    N[f"tc{key}{w}{tag}"] = f"{r_.t_ctrl:.1f}".replace("-", "$-$")
                    N[f"b{key}{w}{tag}"] = f"{r_.b:.3f}".replace("-", "$-$")
                    N[f"tA{key}{w}{tag}"] = f"{r_.t_A:.1f}".replace("-", "$-$")
                    N[f"tB{key}{w}{tag}"] = f"{r_.t_B:.1f}".replace("-", "$-$")
                    N[f"bp{key}{w}{tag}"] = f"{abs(r_.b) * sig * np.sqrt(hh) * 1e4:.1f}"
        go = g[~g.own_return.astype(bool)]
        N[f"corrCtrlRaw{tag}"] = f"{go[['t', 't_ctrl']].corr().iloc[0, 1]:.2f}"


def table_families(N):
    """Multiple testing on intraday bars, volatility-scaled and BTC-hedged targets."""
    fams = []
    for iv in ("5m", "1h"):
        _, _, mt = _load(iv)
        fams += [mt["raw"], mt["ctrl"]]
    resf = []
    for iv in ("5m", "1h"):
        _, _, mt = _load(iv)
        resf += [mt["res_raw"], mt["res_ctrl"]]

    def block(F):
        def row(label, key, fmt=comma):
            return " & ".join([label] + [fmt(d[key]) for d in F]) + r" \\"
        return [
            row("Tests in the family", "K"),
            row(r"$|t| > 1.96$", "n_abs_t_gt_196"),
            row(r"\quad expected if the tests were independent", "expected_196", lambda x: f"{x:.0f}"),
            row(r"$|t| > 3.00$", "n_abs_t_gt_3"),
            row(r"Holm, 5\% family-wise error", "holm"),
            row(r"Benjamini and Hochberg, 5\% FDR", "bh"),
            row(r"Bootstrap critical value for max $|t|$", "boot_max_crit", lambda x: f"{x:.2f}"),
            row(r"\quad rejections, step-down", "rw"),
            row(r"Largest $|t|$", "max_abs_t", lambda x: f"{x:.1f}"),
        ]
    lines = [r"\multicolumn{5}{l}{\textit{Panel A. Volatility-scaled return}}\\[2pt]"] + block(fams) + \
            [r"\midrule", r"\multicolumn{5}{l}{\textit{Panel B. BTC-hedged return}}\\[2pt]"] + block(resf)
    (TAB / "mtest_intraday.tex").write_text("\n".join(lines) + "\n")


def table_horizons(N):
    """For every bar size and horizon: rejections without and with controls."""
    out = []
    for iv in ("5m", "1h", "1d"):
        g, r, _ = _load(iv)
        lab = {"5m": "Five-minute", "1h": "Hourly", "1d": "Daily"}[iv]
        first = True
        for h in sorted(g.h.unique()):
            x, y = g[g.h == h], r[r.h == h]
            xo = x[~x.own_return.astype(bool)]
            yo = y[~y.own_return.astype(bool)]
            vals = [comma((x.t.abs() > 1.96).sum()), comma(x.rw.fillna(False).astype(bool).sum()),
                    comma((xo.t_ctrl.abs() > 1.96).sum()), comma(xo.rw_c.fillna(False).astype(bool).sum()),
                    comma(yo.rw_c.fillna(False).astype(bool).sum()), f"{x.t.abs().max():.1f}"]
            out.append(" & ".join([lab if first else "", HLAB[iv][int(h)]] + vals) + r" \\")
            first = False
        out.append(r"\midrule")
    (TAB / "horizons.tex").write_text("\n".join(out[:-1]) + "\n")


def table_top_iv(N, iv, n=8):
    g, _, mt = _load(iv)
    s = json.load(open(RES / iv / "sample.json"))
    sig = s["sigma_median"]
    hs = CONFIG[iv]["horizons"]
    x = g[~g.own_return.astype(bool)]
    best = x.groupby(["dataset", "column"]).t.apply(lambda v: v.abs().max()).sort_values(ascending=False)
    # Leave out columns that are transformations of one already listed (bid share and ask share,
    # imbalance ratio): signals correlated above 0.95 in absolute value on daily bars.
    corr = pd.read_csv(RES / "corr.csv", index_col=0)
    picked = []
    for ds, col in best.index:
        k = f"{ds}:{col}"
        if any(k in corr.index and p_ in corr.index and abs(corr.loc[k, p_]) > 0.95 for p_ in picked):
            continue
        if sum(p_.startswith(ds + ":") for p_ in picked) == 2:
            continue
        picked.append(k)
        if len(picked) == n:
            break
    rows_a, rows_b, bps = [], [], []
    for ds, col in [tuple(p_.split(":", 1)) for p_ in picked]:
        c = x[(x.dataset == ds) & (x.column == col)].set_index("h").reindex(hs)
        bp = c.b.iloc[0] * sig * 1e4
        bps.append((abs(bp), col))
        lab = tt(col)
        rows_a.append(" & ".join([lab] + [f(c.loc[h, "b"]) for h in hs] + [f"{abs(bp):.2f}"]) + r" \\")
        rows_a.append(" & ".join([""] + [ft(c.loc[h, "t"]) for h in hs] + [""]) + r" \\")
        rows_b.append(" & ".join([lab] + [f(c.loc[h, "b_ctrl"]) for h in hs] + [""]) + r" \\")
        rows_b.append(" & ".join([""] + [ft(c.loc[h, "t_ctrl"]) for h in hs] + [""]) + r" \\")
    k = len(hs) + 2
    body = ([rf"\multicolumn{{{k}}}{{l}}{{\textit{{Panel A. Without controls}}}}\\[2pt]"] + rows_a +
            [r"\midrule", rf"\multicolumn{{{k}}}{{l}}{{\textit{{Panel B. With controls}}}}\\[2pt]"] + rows_b)
    (TAB / f"top_{iv}.tex").write_text("\n".join(body) + "\n")
    N[f"maxBp{TAG[iv]}"] = f"{max(bps)[0]:.2f}"
    N[f"maxBpCol{TAG[iv]}"] = tt(max(bps)[1])
    top = best.index[0]
    c = x[(x.dataset == top[0]) & (x.column == top[1])].set_index("h")
    tag = TAG[iv]
    N[f"topCol{tag}"] = tt(top[1])
    N[f"topT{tag}"] = f"{c.t.iloc[0]:.1f}".replace("-", "$-$")
    N[f"topB{tag}"] = f"{c.b.iloc[0]:.3f}".replace("-", "$-$")
    N[f"topBp{tag}"] = f"{abs(c.b.iloc[0]) * sig * 1e4:.2f}"
    N[f"topTLast{tag}"] = f"{c.t.iloc[-1]:.1f}".replace("-", "$-$")


def figure_horizons():
    """Largest |t| and share of |t| > 1.96 at every horizon, five minutes to twenty days."""
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6})
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.1))
    styles = {"5m": ("#000000", "o"), "1h": ("#1f4e79", "s"), "1d": ("#a12a2a", "^")}
    for iv in ("5m", "1h", "1d"):
        g, _, mt = _load(iv)
        hs = sorted(g.h.unique())
        x = [h * MINUTES[iv] for h in hs]
        o = g[~g.own_return.astype(bool)]
        mx = [g[g.h == h].t.abs().max() for h in hs]
        mxc = [o[o.h == h].t_ctrl.abs().max() for h in hs]
        sh = [(g[g.h == h].t.abs() > 1.96).mean() * 100 for h in hs]
        col, m = styles[iv]
        lab = {"5m": "Five-minute bars", "1h": "Hourly bars", "1d": "Daily bars"}[iv]
        ax[0].plot(x, mx, color=col, marker=m, ms=3.5, lw=1, label=lab)
        ax[0].plot(x, mxc, color=col, marker=m, ms=3.5, lw=0.8, ls="--", mfc="white")
        ax[0].hlines(mt["raw"]["boot_max_crit"], x[0], x[-1], color=col, lw=0.5, ls=":")
        ax[1].plot(x, sh, color=col, marker=m, ms=3.5, lw=1, label=lab)
        # The 95th percentile of the same share in the bootstrap samples under the null, which keep
        # the dependence among the tests: the benchmark for each point.
        bh_ = mt["raw"]["by_horizon"]
        null = [bh_[str(int(h))]["n196_null_p95"] / bh_[str(int(h))]["K"] * 100 for h in hs]
        ax[1].plot(x, null, color=col, lw=0.8, ls=":")
    for a in ax:
        a.set_xscale("log")
        a.set_xticks([5, 60, 1440, 28800])
        a.set_xticklabels(["5 min", "1 hour", "1 day", "20 days"])
        a.set_xlabel("Horizon")
    ax[0].set_yscale("log")
    ax[0].set_yticks([2, 3, 5, 10, 20, 30])
    ax[0].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_ylabel("Largest |t|")
    ax[0].set_title("Panel A. Largest t-statistic", loc="left", fontsize=10)
    ax[1].axhline(5, color="#8c8c8c", lw=0.6, ls=":")
    ax[1].set_ylabel("Tests with |t| > 1.96 (%)")
    ax[1].set_title("Panel B. Share of rejections", loc="left", fontsize=10)
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_horizons.pdf", bbox_inches="tight")
    plt.close(fig)


def spreads(N):
    """Median quoted half-spread on the days of each intraday sample (daily average spread / 2)."""
    import polars as pl
    from tables import DATA_DIR
    sp = pl.read_parquet(DATA_DIR / "panel" / "spread_raw.parquet")
    for iv, tag in TAG.items():
        u = pl.read_parquet(DATA_DIR / f"universe_{iv}.parquet").select("symbol", "date")
        h = (sp.join(u, on=["symbol", "date"], how="inner")["spread_bps_avg"] / 2).drop_nulls()
        N[f"halfSpread{tag}"] = f"{h.median():.2f}"
        N[f"roundTrip{tag}"] = f"{2 * h.median():.2f}"


def write(N):
    if not (RES / "5m" / "mtest.json").exists() or not (RES / "1h" / "mtest.json").exists():
        return
    spreads(N)
    numbers(N)
    table_families(N)
    table_horizons(N)
    for iv in ("5m", "1h"):
        table_top_iv(N, iv)
    figure_horizons()
