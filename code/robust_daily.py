"""Robustness of the daily results the text relies on.

    python3 robust_daily.py

1. Funding. Perpetual futures pay funding, so a price return is not what a long position earns.
   For the columns tied to the basis, open interest and the run lengths, the regressions with
   controls are repeated on returns net of funding: the forward log return less the funding a long
   position pays over the horizon, approximated by three times each day's last funding rate (as in
   Section V), and for the BTC-hedged return, less beta times the same for Bitcoin.
2. Which control matters. For the longest buy and sell runs, the BTC-hedged regressions are run with
   no controls, each control alone, all controls, and all controls but one.
3. The controls as signals for the BTC-hedged return (Table VIII reports them for the
   volatility-scaled return).
4. The basis in dollars. The z-score of the average basis in dollars is compared with that of the
   basis in basis points, and the regression of the BTC-hedged return on the dollar version is
   repeated with the basis-point version, and its product with the price z-score, as extra controls.
Writes results/robust_daily.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import polars as pl

from tests import CONTROLS, END, PANEL, RES, START, fe_dk, lags

BTC = "perpetual-BTC-USDT:USDT"
FUND_COLS = [("basis", "basis_mean"), ("basis", "mark_price_spread_mean"), ("basis", "basis_bps"),
             ("open_interest", "open_interest"), ("open_interest", "open_interest_notional"),
             ("run_structure", "sell_run_max_len"), ("run_structure", "buy_run_max_len"),
             ("funding", "funding_rate")]
HS = [1, 5, 10, 20]
Y_CLIP = 4.0


def load():
    tg = pl.read_parquet(PANEL / "targets.parquet").filter((pl.col("date") >= START) & (pl.col("date") <= END))
    f = pl.read_parquet(PANEL / "funding_raw.parquet").select("symbol", "date", (pl.col("funding_rate") * 3).alias("f"))
    tg = tg.join(f, on=["symbol", "date"], how="left").sort("symbol", "date")
    # Funding paid by a long over days t+1 ... t+h.
    tg = tg.with_columns([pl.sum_horizontal([pl.col("f").shift(-k).over("symbol") for k in range(1, h + 1)])
                          .alias(f"F_{h}") for h in HS])
    btc = tg.filter(pl.col("symbol") == BTC).select(
        "date", *[pl.col(f"ret_{h}").alias(f"rb_{h}") for h in HS], *[pl.col(f"F_{h}").alias(f"Fb_{h}") for h in HS])
    tg = tg.join(btc, on="date", how="left")
    out = []
    for h in HS:
        sc = pl.col("sigma") * np.sqrt(h)
        out += [
            (pl.col(f"ret_{h}") / sc).clip(-Y_CLIP, Y_CLIP).alias(f"vsp_{h}"),
            ((pl.col(f"ret_{h}") - pl.col(f"F_{h}")) / sc).clip(-Y_CLIP, Y_CLIP).alias(f"vsf_{h}"),
            ((pl.col(f"ret_{h}") - pl.col("beta") * pl.col(f"rb_{h}")) / sc).clip(-Y_CLIP, Y_CLIP).alias(f"resp_{h}"),
            ((pl.col(f"ret_{h}") - pl.col(f"F_{h}") - pl.col("beta") * (pl.col(f"rb_{h}") - pl.col(f"Fb_{h}"))) / sc)
            .clip(-Y_CLIP, Y_CLIP).alias(f"resf_{h}"),
        ]
    tg = tg.with_columns(out).filter(pl.col("in_univ"))
    return tg


def est(d: pl.DataFrame, zcol: str, ycol: str, h: int, controls: list[str], dates_index):
    need = [zcol, ycol] + controls
    s = d.select(["symbol", "date"] + need).drop_nulls()
    s = s.filter(pl.all_horizontal([pl.col(c).is_finite() for c in need]))
    if s.height < 1000:
        return np.nan, np.nan, s.height
    _, sid = np.unique(s["symbol"].to_numpy(), return_inverse=True)
    did = np.array([dates_index[x] for x in s["date"].to_list()], dtype=np.int64)
    C = s.select(controls).to_numpy().astype(np.float64) if controls else None
    b, t, n, *_ = fe_dk(s[zcol].to_numpy().astype(np.float64), s[ycol].to_numpy().astype(np.float64),
                        sid, did, len(dates_index), lags(h), C=C)
    return b, t, n


def main():
    tg = load()
    dates = tg["date"].unique().sort().to_list()
    di = {x: i for i, x in enumerate(dates)}
    rows = []
    z = {}
    for ds in sorted({d for d, _ in FUND_COLS}):
        cols = [c for d, c in FUND_COLS if d == ds]
        z[ds] = pl.read_parquet(PANEL / f"{ds}.parquet", columns=["symbol", "date"] + cols)
    d = tg
    for ds, zz in z.items():
        d = d.join(zz.rename({c: f"{ds}:{c}" for c in zz.columns if c not in ("symbol", "date")}),
                   on=["symbol", "date"], how="left")
    nb = d.filter(pl.col("symbol") != BTC)
    # 1. Funding.
    for ds, col in FUND_COLS:
        k = f"{ds}:{col}"
        for h in HS:
            for tgt, frame in (("vs", d), ("res", nb)):
                for kind in ("price", "funding"):
                    y = f"{tgt}{'p' if kind == 'price' else 'f'}_{h}" if tgt == "vs" else f"res{'p' if kind == 'price' else 'f'}_{h}"
                    b, t, n = est(frame, k, y, h, CONTROLS, di)
                    rows.append(dict(check="funding", column=k, h=h, target=tgt, spec=kind, b=b, t=t, n=n))
    # 2. Which control matters, for the run lengths on the BTC-hedged return.
    for col in ("run_structure:sell_run_max_len", "run_structure:buy_run_max_len"):
        for h in (1, 5, 20):
            specs = [("none", [])] + [(f"only {c}", [c]) for c in CONTROLS] + [("all", CONTROLS)] + \
                    [(f"all but {c}", [x for x in CONTROLS if x != c]) for c in CONTROLS]
            for name, cs in specs:
                b, t, n = est(nb, col, f"resp_{h}", h, cs, di)
                rows.append(dict(check="ablation", column=col, h=h, target="res", spec=name, b=b, t=t, n=n))
    # 3. The controls as signals for the BTC-hedged return.
    for c in CONTROLS:
        cc = nb.with_columns(pl.col(c).clip(-3, 3).alias(f"sig:{c}"))
        for h in (1, 5, 20):
            b, t, n = est(cc, f"sig:{c}", f"resp_{h}", h, [], di)
            rows.append(dict(check="control_as_signal", column=c, h=h, target="res", spec="none", b=b, t=t, n=n))
    # 4. The basis in dollars against the basis in basis points.
    bb = nb.with_columns((pl.col("basis:basis_bps") * pl.col("c_zp")).alias("bps_x_zp"))
    for h in (10, 20):
        for name, cs in (("controls", CONTROLS), ("controls+bps", CONTROLS + ["basis:basis_bps"]),
                         ("controls+bps+bps*zp", CONTROLS + ["basis:basis_bps", "bps_x_zp"])):
            b, t, n = est(bb, "basis:basis_mean", f"resp_{h}", h, cs, di)
            rows.append(dict(check="basis_dollars", column="basis:basis_mean", h=h, target="res", spec=name,
                             b=b, t=t, n=n))
    m = nb.select("basis:basis_mean", "basis:basis_bps", "c_zp").drop_nulls().to_pandas().corr()
    rows.append(dict(check="basis_corr", column="basis_mean~basis_bps", h=0, target="", spec="",
                     b=m.iloc[0, 1], t=np.nan, n=0))
    rows.append(dict(check="basis_corr", column="basis_mean~c_zp", h=0, target="", spec="",
                     b=m.iloc[0, 2], t=np.nan, n=0))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "robust_daily.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(out.pivot_table(index=["check", "column", "h", "target"], columns="spec", values="t").round(2))


if __name__ == "__main__":
    main()
