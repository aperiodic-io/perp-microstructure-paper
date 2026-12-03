"""Numbers and tables for the robustness checks: robust_daily.py, robust_intraday.py and the
samples of the five-minute contracts on hourly and daily bars (1h30, 1d30). Called by tables.py."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tables import RES, TAB, comma, tt, word as numword


def _t(x: float) -> str:
    return f"{x:.1f}".replace("-", "$-$")


def daily(N):
    p = RES / "robust_daily.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    f = d[d.check == "funding"].pivot_table(index=["column", "target", "h"], columns="spec", values="t")
    for key, col, tgt, h in (("BasisMean", "basis:basis_mean", "res", 20), ("MarkSpread", "basis:mark_price_spread_mean", "res", 20),
                             ("SellRun", "run_structure:sell_run_max_len", "res", 1),
                             ("BuyRun", "run_structure:buy_run_max_len", "res", 20),
                             ("OI", "open_interest:open_interest", "res", 1)):
        N[f"fundP{key}"] = _t(f.loc[(col, tgt, h), "price"])
        N[f"fundF{key}"] = _t(f.loc[(col, tgt, h), "funding"])
    sig = f[(f.price.abs() > 1.96)]
    N["fundMaxChange"] = f"{(sig.price - sig.funding).abs().max():.1f}"
    a = d[d.check == "ablation"].set_index(["column", "h", "spec"]).t
    for key, col, h in (("Sell", "run_structure:sell_run_max_len", 1), ("Buy", "run_structure:buy_run_max_len", 20)):
        N[f"abl{key}None"] = _t(a[(col, h, "none")])
        N[f"abl{key}Zdv"] = _t(a[(col, h, "only c_zdv")])
        N[f"abl{key}All"] = _t(a[(col, h, "all")])
        N[f"abl{key}NoZdv"] = _t(a[(col, h, "all but c_zdv")])
    c = d[d.check == "control_as_signal"].set_index(["column", "h"]).t
    N["tZdvResOne"], N["tZdvResTwenty"] = _t(c[("c_zdv", 1)]), _t(c[("c_zdv", 20)])
    b = d[d.check == "basis_dollars"].set_index(["h", "spec"]).t
    N["tBasisBpsCtrlTwenty"] = _t(b[(20, "controls+bps+bps*zp")])
    N["tBasisBpsCtrlTen"] = _t(b[(10, "controls+bps+bps*zp")])
    cr = d[d.check == "basis_corr"].set_index("column").b
    N["corrBasisMeanBps"] = f"{cr['basis_mean~basis_bps']:.2f}"


def intraday(N):
    for iv, tag in (("5m", "Five"), ("1h", "Hour")):
        p = RES / iv / "robust.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p).set_index(["column", "h", "spec", "target"]).t
        h1 = int(pd.read_csv(p).h.min())
        for key, col in (("Imb", "l1_imbalance:imbalance"), ("ImbFive", "l2_imbalance:imbalance_ratio_5"),
                         ("Flow", "flow:volume_delta_notional"), ("Run", "run_structure:run_imbalance"),
                         ("ImbAvg", "l1_imbalance:imbalance_avg"),
                         ("ImbFiveAvg", "l2_imbalance:imbalance_ratio_5_avg"),
                         ("OIChg", "open_interest:open_interest_pct_change")):
            for tg in ("base", "mid", "skip"):
                if (col, h1, "controls", tg) in d.index:
                    N[f"rb{key}{tg.capitalize()}{tag}"] = _t(d[(col, h1, "controls", tg)])
            if (col, h1, "controls+close", "base") in d.index:
                N[f"rb{key}Close{tag}"] = _t(d[(col, h1, "controls+close", "base")])


def same_sample(N):
    """Table: on the contracts and days of the five-minute sample, every bar size and horizon."""
    lab = {"5m": "Five-minute", "1h30": "Hourly", "1d30": "Daily"}
    hl = {"5m": {1: "5m", 3: "15m", 6: "30m", 12: "1h", 24: "2h"},
          "1h30": {1: "1h", 2: "2h", 4: "4h", 8: "8h", 12: "12h", 24: "24h"},
          "1d30": {1: "1d", 2: "2d", 3: "3d", 5: "5d", 10: "10d", 20: "20d"}}
    if not all((RES / iv / "mtest.json").exists() for iv in lab):
        return
    out = []
    for iv in lab:
        mt = json.load(open(RES / iv / "mtest.json"))
        g = pd.read_csv(RES / iv / "grid_mt.csv")
        first = True
        for h in sorted(g.h.unique()):
            r, c = mt["raw"]["by_horizon"][str(int(h))], mt["ctrl"]["by_horizon"][str(int(h))]
            x = g[g.h == h]
            out.append(" & ".join([lab[iv] if first else "", hl[iv][int(h)], comma(r["n196"]),
                                   f"{r['n196_null_p95']:.0f}", comma(r["rw"]), comma(c["n196"]), comma(c["rw"]),
                                   f"{x.t.abs().max():.1f}"]) + r" \\")
            first = False
        out.append(r"\midrule")
        tag = {"5m": "SFive", "1h30": "SHour", "1d30": "SDay"}[iv]
        N[f"nRWRaw{tag}"] = numword(mt["raw"]["rw"])
        N[f"nRWCtrl{tag}"] = numword(mt["ctrl"]["rw"])
        N[f"maxT{tag}"] = f"{mt['raw']['max_abs_t']:.1f}"
        N[f"crit{tag}"] = f"{mt['raw']['boot_max_crit']:.2f}"
        N[f"cntP{tag}"] = (r"$p < 0.001$" if mt["raw"]["count196_pvalue"] < 0.001
                           else f"$p = {mt['raw']['count196_pvalue']:.3f}$")
    (TAB / "samesample.tex").write_text("\n".join(out[:-1]) + "\n")
    # The horizons that five-minute and hourly bars share: one and two hours.
    m5 = json.load(open(RES / "5m" / "mtest.json"))["raw"]["by_horizon"]
    m1 = json.load(open(RES / "1h30" / "mtest.json"))["raw"]["by_horizon"]
    for k5, k1, w in (("12", "1", "OneH"), ("24", "2", "TwoH")):
        N[f"rwSFive{w}"], N[f"rwSHour{w}"] = comma(m5[k5]["rw"]), comma(m1[k1]["rw"])
        N[f"sigSFive{w}"], N[f"sigSHour{w}"] = comma(m5[k5]["n196"]), comma(m1[k1]["n196"])
    # Daily bars of the five-minute sample against the full daily sample, for the strongest
    # column with controls.
    d30 = pd.read_csv(RES / "1d30" / "grid_mt.csv")
    d30 = d30[~d30.own_return.astype(bool)]
    top = d30.loc[d30.t_ctrl.abs().idxmax()]
    full = pd.read_csv(RES / "grid_mt.csv").set_index(["dataset", "column", "h"])
    N["topCtrlColSDay"] = tt(top.column)
    N["topCtrlHSDay"] = numword(int(top.h))
    N["topCtrlTSDay"] = _t(top.t_ctrl)
    N["topCtrlTFull"] = _t(full.loc[(top.dataset, top.column, int(top.h)), "t_ctrl"])
    mc = json.load(open(RES / "1d30" / "mtest.json"))["ctrl"]["by_horizon"]
    N["rwCtrlSDayLast"] = numword(mc[str(max(int(k) for k in mc))]["rw"])


def write(N):
    daily(N)
    intraday(N)
    same_sample(N)
