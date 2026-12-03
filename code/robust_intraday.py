"""Robustness of the intraday results for the columns the text discusses.

    python3 robust_intraday.py 5m
    python3 robust_intraday.py 1h

For each column and horizon h, three targets on the same bars:
  base   the volatility-scaled return from the last trade of bar t to the last trade of bar t+h
         (the target of the main tests);
  mid    the same from the midpoint of the best bid and ask at the end of bar t to the midpoint at
         the end of bar t+h, so a last trade on the bid or the ask (bid-ask bounce) cannot move it;
  skip   the return from the last trade of bar t+1 to the last trade of bar t+1+h: a trader who
         sees the signal at the end of bar t and needs one bar to act.
Each is estimated without and with the controls, with fixed effects for contract and bar of day and
Driscoll-Kraay standard errors from daily sums, as in tests_intraday.py. For the averages of the
book over the bar, a third specification adds the book at the end of the bar to the controls.
Writes results/<interval>/robust.csv.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from intraday import CONFIG
from tests import lrv
from tests_intraday import demean2

DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["l1_imbalance:imbalance", "l1_imbalance:bid_percentage", "l2_imbalance:imbalance_ratio_5",
           "flow:volume_delta_notional", "run_structure:run_imbalance", "l1_imbalance:imbalance_avg",
           "l2_imbalance:imbalance_ratio_5_avg", "open_interest:open_interest_pct_change",
           "basis:mark_price_spread_bps"]
# For an average of the book over the bar, the book at the end of the bar.
CLOSE_OF = {"l1_imbalance:imbalance_avg": "l1_imbalance:imbalance",
            "l2_imbalance:imbalance_ratio_5_avg": "l2_imbalance:imbalance_ratio_5"}
HSEL = {"5m": [1, 3, 12], "1h": [1, 2, 12]}
Y_CLIP = 4.0


def raw(iv: str, ds: str, sym: str, col: str, name: str) -> pl.DataFrame | None:
    p = DATA_DIR / f"raw_{iv}" / ds / f"{sym}.parquet"
    if not p.exists():
        return None
    d = pl.read_parquet(p, columns=["time", col]).filter(pl.col(col) > 0)
    return d.select("time", pl.col(col).cast(pl.Float64).log().alias(name)).unique("time")


def build(iv: str) -> pl.DataFrame:
    c = CONFIG[iv]
    bar = pl.duration(minutes=1440 // c["bars_per_day"])
    H = HSEL[iv]
    controls = [f"c_p{k}" for k in c["past"]] + ["c_zp", "c_zdv", "c_zvol"]
    frames = []
    for f in sorted((DATA_DIR / f"panel_{iv}").glob("*.parquet")):
        sch = pl.read_parquet_schema(f)
        zc = [k for k in COLUMNS if k in sch]
        p = pl.read_parquet(f, columns=["symbol", "time", "date", "bod", "sigma"] + controls
                            + [f"vs_{h}" for h in H] + zc)
        p = p.filter((pl.col("date") >= c["start"]) & (pl.col("date") <= c["end"]))
        sym = p["symbol"][0]
        lc, lm = raw(iv, "ohlcv", sym, "close", "lc"), raw(iv, "l1_price", sym, "midprice", "lm")
        if lc is None or lm is None:
            continue
        r = lc.join(lm, on="time", how="full", coalesce=True)

        def at(k: int, col: str, name: str) -> pl.DataFrame:
            return r.select((pl.col("time") - bar * k).alias("time"), pl.col(col).alias(name))

        p = p.join(at(0, "lm", "lm0"), on="time", how="left").join(at(1, "lc", "lc1"), on="time", how="left")
        for h in H:
            p = p.join(at(h, "lm", f"lm_{h}"), on="time", how="left") \
                 .join(at(1 + h, "lc", f"lck_{h}"), on="time", how="left")
            sc = pl.col("sigma") * np.sqrt(h)
            p = p.with_columns(((pl.col(f"lm_{h}") - pl.col("lm0")) / sc).clip(-Y_CLIP, Y_CLIP).alias(f"mid_{h}"),
                               ((pl.col(f"lck_{h}") - pl.col("lc1")) / sc).clip(-Y_CLIP, Y_CLIP).alias(f"skip_{h}"),
                               pl.col(f"vs_{h}").alias(f"base_{h}"))
        frames.append(p.select(["symbol", "date", "bod"] + controls + zc
                               + [f"{t}_{h}" for h in H for t in ("base", "mid", "skip")]))
    return pl.concat(frames, how="diagonal_relaxed")


def fit(z, Y, did, D, L, sid, bid, C=None):
    """Slopes and daily-sum Driscoll-Kraay t-statistics of each column of Y on z (two-way FE)."""
    ns, nb = sid.max() + 1, bid.max() + 1
    M = np.column_stack([z, Y] + ([C] if C is not None else []))
    Mt = demean2(M, sid, ns, bid, nb)
    zt, Yt = Mt[:, 0], Mt[:, 1:1 + Y.shape[1]]
    if C is not None:
        Ct = Mt[:, 1 + Y.shape[1]:]
        P = np.linalg.solve(Ct.T @ Ct, Ct.T)
        zt = zt - Ct @ (P @ zt)
        Yt = Yt - Ct @ (P @ Yt)
    sxx = float(zt @ zt)
    out = []
    for j in range(Yt.shape[1]):
        b = float(zt @ Yt[:, j]) / sxx
        e = Yt[:, j] - b * zt
        g = np.bincount(did, weights=zt * e, minlength=D)
        out.append((b, b / (np.sqrt(lrv(g, L)) / sxx)))
    return out


def main(iv: str):
    c = CONFIG[iv]
    H = HSEL[iv]
    d = build(iv)
    controls = [f"c_p{k}" for k in c["past"]] + ["c_zp", "c_zdv", "c_zvol"]
    days = d["date"].unique().sort()
    d = d.join(pl.DataFrame({"date": days, "did": np.arange(len(days))}), on="date")
    D = len(days)
    rows = []
    for col in [k for k in COLUMNS if k in d.columns]:
        extra = [CLOSE_OF[col]] if col in CLOSE_OF else []
        need = [col] + controls + extra + [f"{t}_{h}" for h in H for t in ("base", "mid", "skip")]
        s = d.select(["symbol", "bod", "did"] + need).drop_nulls().filter(
            pl.all_horizontal([pl.col(k).is_finite() for k in need]))
        sid = s["symbol"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
        _, sid = np.unique(sid, return_inverse=True)
        _, bid = np.unique(s["bod"].to_numpy(), return_inverse=True)
        did = s["did"].to_numpy().astype(np.int64)
        z = s[col].to_numpy().astype(np.float64)
        ycols = [f"{t}_{h}" for h in H for t in ("base", "mid", "skip")]
        Y = s.select(ycols).to_numpy().astype(np.float64)
        C = s.select(controls).to_numpy().astype(np.float64)
        specs = [("none", None), ("controls", C)]
        if extra:
            specs.append(("controls+close", np.column_stack([C, s.select(extra).to_numpy().astype(np.float64)])))
        for spec, CC in specs:
            for h in H:
                L = -(-h // c["bars_per_day"]) + 8
                idx = [ycols.index(f"{t}_{h}") for t in ("base", "mid", "skip")]
                for (b, t), k in zip(fit(z, Y[:, idx], did, D, L, sid, bid, CC), ("base", "mid", "skip")):
                    rows.append(dict(iv=iv, column=col, h=h, spec=spec, target=k, b=b, t=t, n=len(z)))
        print(iv, col, len(z), flush=True)
    out = ROOT / "results" / iv / "robust.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    print(pd.DataFrame(rows).pivot_table(index=["column", "h", "spec"], columns="target", values="t").round(1))


if __name__ == "__main__":
    main(sys.argv[1])
