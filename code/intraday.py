"""Intraday samples: hourly bars for the full universe, five-minute bars for the 30 largest contracts.

    python3 intraday.py windows      # writes DATA_DIR/windows_{1h,5m}.json and universe_{1h,5m}.parquet
    python3 download.py --stage windows --interval 1h --http2
    python3 download.py --stage windows --interval 5m --http2
    python3 intraday.py panel 1h     # per-contract signal and target files under DATA_DIR/panel_1h/
    python3 intraday.py panel 5m

Membership. A bar on day d belongs to the sample if its contract was in the universe at the close
of day d-1, so membership is known before any bar of the day starts. The hourly sample uses the
daily top-100 universe of the paper; the five-minute sample keeps the 30 largest contracts by
trailing 30-day dollar volume, from 1 December 2024 to 30 November 2026.

Signals, targets and controls follow the daily design with every window measured in days and
converted to bars: the z-score uses the previous 60 days of bars, ex ante volatility the last
30 days of one-bar returns, the Bitcoin beta the last 60 days of one-bar returns.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
BTC = "perpetual-BTC-USDT:USDT"

CONFIG = {
    "1h": {"bars_per_day": 24, "top": 100, "start": date(2020, 6, 1), "end": date(2026, 11, 30),
           "horizons": [1, 2, 4, 8, 12, 24], "split": date(2023, 6, 1),
           "past": [1, 24, 120, 480]},             # 1 hour, 1, 5 and 20 days
    "5m": {"bars_per_day": 288, "top": 30, "start": date(2024, 12, 1), "end": date(2026, 11, 30),
           "horizons": [1, 3, 6, 12, 24], "split": date(2025, 12, 1),
           "past": [1, 12, 288, 1440]},            # 5 minutes, 1 hour, 1 and 5 days
    # The same contracts and days as the five-minute sample, on hourly and daily bars: the check
    # that the fall in predictability with the horizon is not a difference between the samples.
    "1h30": {"bars_per_day": 24, "top": 30, "start": date(2024, 12, 1), "end": date(2026, 11, 30),
             "horizons": [1, 2, 4, 8, 12, 24], "split": date(2025, 12, 1),
             "past": [1, 24, 120, 480], "raw": "1h"},
    "1d30": {"bars_per_day": 1, "top": 30, "start": date(2024, 12, 1), "end": date(2026, 11, 30),
             "horizons": [1, 2, 3, 5, 10, 20], "split": date(2025, 12, 1),
             "past": [1, 5, 20, 60], "raw": "1d"},
}
Z_DAYS, VOL_DAYS, BETA_DAYS = 60, 30, 60
Z_CLIP, Y_CLIP = 3.0, 4.0
DATASETS = ["flow", "trade_size", "range", "impact", "updownticks", "run_structure", "returns",
            "slippage", "l1_price", "l1_imbalance", "l1_liquidity", "l2_imbalance", "l2_liquidity",
            "basis", "funding", "open_interest", "derivative_price", "ohlcv"]
PRICE_LEVEL = {
    "ohlcv": {"open", "high", "low", "close"},
    "l1_price": {"ask_price", "bid_price", "midprice", "weighted_midprice", "bid_price_twap",
                 "ask_price_twap", "bid_price_vwap", "ask_price_vwap"},
    "derivative_price": {"last_price", "index_price", "mark_price"},
    "range": {"price_mean", "price_median", "range", "price_std", "price_variance",
              "price_skewness", "price_kurtosis", "price_cv"},
}
EMPTY = {("flow", "flow_toxicity_score")}   # empty in the files (Section I)


def membership(iv: str) -> pl.DataFrame:
    """symbol, date (the bar's day), in_univ: member at the close of the previous day."""
    c = CONFIG[iv]
    u = pl.read_parquet(DATA_DIR / "universe.parquet")
    u = u.with_columns(((pl.col("rank") <= c["top"]) & (pl.col("date") >= c["start"] - timedelta(days=1)) &
                        (pl.col("date") <= c["end"] - timedelta(days=1))).alias("m"))
    u = u.filter("m").select("symbol", (pl.col("date") + timedelta(days=1)).alias("date"))
    return u.with_columns(pl.lit(True).alias("in_univ"))


def windows():
    for iv in CONFIG:
        m = membership(iv)
        m.write_parquet(DATA_DIR / f"universe_{iv}.parquet")
        w = m.group_by("symbol").agg(pl.col("date").min().alias("a"), pl.col("date").max().alias("b"))
        out = {}
        for s, a, b in w.iter_rows():
            # 70 days before the first day for the 60-day windows, 2 days after the last for the
            # forward returns (the longest horizon is one day).
            out[s] = [max(a - timedelta(days=70), date(2019, 9, 1)).isoformat(),
                      min(b + timedelta(days=2), CONFIG[iv]["end"]).isoformat()]
        out.setdefault(BTC, [(CONFIG[iv]["start"] - timedelta(days=70)).isoformat(), CONFIG[iv]["end"].isoformat()])
        (DATA_DIR / f"windows_{iv}.json").write_text(json.dumps(out, indent=0))
        print(iv, "contracts", len(out), "contract-days", m.height, "contract-bars",
              m.height * CONFIG[iv]["bars_per_day"], flush=True)


def _z(expr: pl.Expr, w: int) -> pl.Expr:
    lag = expr.shift(1)
    mu = lag.rolling_mean(w, min_samples=w // 2)
    sd = lag.rolling_std(w, min_samples=w // 2)
    return pl.when(sd > 0).then((expr - mu) / sd).otherwise(None).clip(-Z_CLIP, Z_CLIP)


def _read(iv: str, ds: str, sym: str) -> pl.DataFrame | None:
    raw = CONFIG[iv].get("raw", iv)
    p = DATA_DIR / ("raw" if raw == "1d" else f"raw_{raw}") / ds / f"{sym}.parquet"
    if not p.exists():
        return None
    df = pl.read_parquet(p)
    return df if df.height else None


def _btc(iv: str) -> pl.DataFrame:
    b = _read(iv, "ohlcv", BTC).select("time", pl.col("close").cast(pl.Float64).log().alias("lp_btc"))
    return b.unique("time").sort("time")


def build_symbol(iv: str, sym: str, memb: pl.DataFrame, btc: pl.DataFrame) -> pl.DataFrame | None:
    c = CONFIG[iv]
    B = c["bars_per_day"]
    every = f"{1440 // B}m"
    o = _read(iv, "ohlcv", sym)
    if o is None:
        return None
    o = o.select("time", pl.col("close").cast(pl.Float64), pl.col("volume_notional").cast(pl.Float64)).unique("time").sort("time")
    grid = pl.DataFrame({"time": pl.datetime_range(o["time"].min(), o["time"].max(), every, eager=True,
                                                   time_unit=o.schema["time"].time_unit)})
    g = grid.join(o, on="time", how="left").join(btc, on="time", how="left")
    W, V, BW = Z_DAYS * B, VOL_DAYS * B, BETA_DAYS * B
    g = g.with_columns(pl.col("close").log().alias("lp"))
    g = g.with_columns((pl.col("lp") - pl.col("lp").shift(1)).alias("r1"),
                       (pl.col("lp_btc") - pl.col("lp_btc").shift(1)).alias("r1_btc"))
    g = g.with_columns(pl.col("r1").rolling_std(V, min_samples=V // 2).alias("sigma"))
    g = g.with_columns(
        (pl.col("r1") * pl.col("r1_btc")).rolling_mean(BW, min_samples=BW // 2).alias("_mxy"),
        (pl.col("r1_btc") ** 2).rolling_mean(BW, min_samples=BW // 2).alias("_mxx"),
        pl.col("r1").rolling_mean(BW, min_samples=BW // 2).alias("_mx"),
        pl.col("r1_btc").rolling_mean(BW, min_samples=BW // 2).alias("_my"),
    ).with_columns(((pl.col("_mxy") - pl.col("_mx") * pl.col("_my")) /
                    (pl.col("_mxx") - pl.col("_my") ** 2)).alias("beta")).drop("_mxy", "_mxx", "_mx", "_my")
    out = []
    for h in c["horizons"]:
        fwd = pl.col("lp").shift(-h) - pl.col("lp")
        fwdb = pl.col("lp_btc").shift(-h) - pl.col("lp_btc")
        scale = pl.col("sigma") * np.sqrt(h)
        res = fwd - pl.col("beta") * fwdb
        out += [(fwd / scale).clip(-Y_CLIP, Y_CLIP).cast(pl.Float32).alias(f"vs_{h}"),
                fwd.sign().cast(pl.Float32).alias(f"dir_{h}"),
                (pl.lit(None) if sym == BTC else (res / scale).clip(-Y_CLIP, Y_CLIP)).cast(pl.Float32).alias(f"res_{h}"),
                fwd.cast(pl.Float32).alias(f"ret_{h}")]
    for k in c["past"]:
        out.append(((pl.col("lp") - pl.col("lp").shift(k)) / (pl.col("sigma") * np.sqrt(k)))
                   .clip(-Y_CLIP, Y_CLIP).cast(pl.Float32).alias(f"c_p{k}"))
    out += [_z(pl.col("lp"), W).cast(pl.Float32).alias("c_zp"),
            _z((pl.col("volume_notional") + 1).log(), W).cast(pl.Float32).alias("c_zdv"),
            _z((pl.col("sigma") + 1e-12).log(), W).cast(pl.Float32).alias("c_zvol")]
    g = g.with_columns(out)
    keep = ["time", "sigma", "beta", "r1"] + [e.meta.output_name() for e in out]
    g = g.select(keep)
    for ds in DATASETS:
        d = _read(iv, ds, sym)
        if d is None:
            continue
        drop = PRICE_LEVEL.get(ds, set())
        cols = [k for k, t in d.schema.items() if k != "time" and k not in drop and t.is_numeric()
                and (ds, k) not in EMPTY]
        d = d.select("time", *[pl.col(k).cast(pl.Float64) for k in cols]).unique("time", keep="last")
        d = grid.join(d, on="time", how="left")
        z = d.select("time", *[_z(pl.when(pl.col(k).is_finite()).then(pl.col(k)).otherwise(None), W)
                               .cast(pl.Float32).alias(f"{ds}:{k}") for k in cols])
        g = g.join(z, on="time", how="left")
    g = g.with_columns(pl.col("time").dt.date().alias("date"),
                       ((pl.col("time").dt.hour().cast(pl.Int32) * 60 + pl.col("time").dt.minute().cast(pl.Int32))
                        // (1440 // B)).cast(pl.Int16).alias("bod"),
                       pl.lit(sym).alias("symbol"))
    g = g.join(memb.filter(pl.col("symbol") == sym).select("date", "in_univ"), on="date", how="left")
    return g.filter(pl.col("in_univ").fill_null(False)).drop("in_univ")


def _work(args):
    iv, sym = args
    out = DATA_DIR / f"panel_{iv}" / f"{sym}.parquet"
    if out.exists():
        return sym, "skip"
    memb = pl.read_parquet(DATA_DIR / f"universe_{iv}.parquet")
    btc = _btc(iv)
    try:
        df = build_symbol(iv, sym, memb, btc)
    except Exception as e:  # reported, the run goes on
        return sym, f"FAIL {e}"
    if df is None or df.height == 0:
        return sym, "empty"
    tmp = out.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.rename(out)
    return sym, df.height


def panel(iv: str, procs: int = 4):
    from multiprocessing import Pool
    (DATA_DIR / f"panel_{iv}").mkdir(parents=True, exist_ok=True)
    syms = list(json.loads((DATA_DIR / f"windows_{iv}.json").read_text()))
    with Pool(procs) as pool:
        for i, (sym, r) in enumerate(pool.imap_unordered(_work, [(iv, s) for s in syms])):
            if i % 25 == 0 or str(r).startswith("FAIL"):
                print(i, sym, r, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "windows":
        windows()
    elif sys.argv[1] == "panel":
        panel(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
