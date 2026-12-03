"""Build the analysis panel from the downloaded daily bars.

Writes
  DATA_DIR/panel/targets.parquet   symbol, date, in_univ, forward returns and targets at each
                                   horizon, ex ante volatility, BTC beta, controls
  DATA_DIR/panel/<dataset>.parquet symbol, date, one z-score column per signal column

Conventions (Section II of the paper):
  * A daily bar is stamped with its start (00:00 UTC) and closes at 24:00 UTC. Everything dated t
    is known at the close of day t.
  * The signal is the trailing z-score of a column against its own previous 60 daily values
    (t-60 ... t-1), at least 30 of them, clipped at +/-3.
  * The forward return from the close of t to the close of t+h is log(P[t+h]/P[t]) with P the
    last traded price (OHLCV close).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import polars as pl

DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
HORIZONS = [1, 2, 3, 5, 10, 20]
# The signal window; PAPER_ZWIN builds the robustness panels of Section IV (20 and 120 days).
Z_WINDOW = int(os.environ.get("PAPER_ZWIN", "60"))
Z_MIN, Z_CLIP = Z_WINDOW // 2, 3.0
OUT = DATA_DIR / ("panel" if Z_WINDOW == 60 else f"panel_z{Z_WINDOW}")
VOL_WINDOW, VOL_MIN = 30, 20
BETA_WINDOW, BETA_MIN = 60, 40
Y_CLIP = 4.0
BTC = "perpetual-BTC-USDT:USDT"

DATASETS = ["flow", "trade_size", "range", "impact", "updownticks", "run_structure", "returns",
            "slippage", "l1_price", "l1_imbalance", "l1_liquidity", "l2_imbalance", "l2_liquidity",
            "basis", "funding", "open_interest", "derivative_price", "ohlcv"]

# Columns that record a price level. Their trailing z-score restates the recent price path, so
# they are left out of the tests (as on aperiodic.io/research).
PRICE_LEVEL = {
    "ohlcv": {"open", "high", "low", "close"},
    "l1_price": {"ask_price", "bid_price", "midprice", "weighted_midprice", "bid_price_twap",
                 "ask_price_twap", "bid_price_vwap", "ask_price_vwap"},
    "derivative_price": {"last_price", "index_price", "mark_price"},
    "range": {"price_mean", "price_median", "range", "price_std", "price_variance",
              "price_skewness", "price_kurtosis", "price_cv"},
}
# range: only range_bps and price_range_ratio are kept, as in the published grid. `range`,
# price_std and price_variance are in price units and the higher moments of the trade-price
# distribution within a day are dominated by the day's drift.


def zscore(col: str) -> pl.Expr:
    lag = pl.col(col).shift(1)
    mu = lag.rolling_mean(Z_WINDOW, min_samples=Z_MIN)
    sd = lag.rolling_std(Z_WINDOW, min_samples=Z_MIN)
    z = ((pl.col(col) - mu) / sd)
    z = pl.when(sd > 0).then(z).otherwise(None).clip(-Z_CLIP, Z_CLIP)
    return z.over("symbol").cast(pl.Float32).alias(col)


def grid() -> pl.DataFrame:
    prices = pl.read_parquet(DATA_DIR / "prices.parquet")
    uni = pl.read_parquet(DATA_DIR / "universe.parquet").select("symbol", "date", "in_univ", "rank")
    syms = set(json.loads((DATA_DIR / "universe_symbols.json").read_text()))
    g = prices.filter(pl.col("symbol").is_in(syms)).join(uni, on=["symbol", "date"], how="left")
    return g.with_columns(pl.col("in_univ").fill_null(False)).sort("symbol", "date")


def build_targets(g: pl.DataFrame) -> pl.DataFrame:
    g = g.with_columns(pl.col("close").log().alias("lp"))
    g = g.with_columns((pl.col("lp") - pl.col("lp").shift(1)).over("symbol").alias("r1"))
    g = g.with_columns(
        pl.col("r1").rolling_std(VOL_WINDOW, min_samples=VOL_MIN).over("symbol").alias("sigma"),
        (pl.col("volume_notional") + 1).log().alias("ldv"),
    )
    btc = g.filter(pl.col("symbol") == BTC).select("date", pl.col("r1").alias("r1_btc"),
                                                   pl.col("lp").alias("lp_btc"))
    g = g.join(btc, on="date", how="left")
    # Trailing 60-day OLS beta on BTC from daily returns.
    xy = (pl.col("r1") * pl.col("r1_btc"))
    g = g.with_columns(
        (pl.col("r1") * pl.col("r1_btc")).alias("_xy"),
        (pl.col("r1_btc") ** 2).alias("_xx"),
    ).with_columns(
        pl.col("_xy").rolling_mean(BETA_WINDOW, min_samples=BETA_MIN).over("symbol").alias("_mxy"),
        pl.col("_xx").rolling_mean(BETA_WINDOW, min_samples=BETA_MIN).over("symbol").alias("_mxx"),
        pl.col("r1").rolling_mean(BETA_WINDOW, min_samples=BETA_MIN).over("symbol").alias("_mx"),
        pl.col("r1_btc").rolling_mean(BETA_WINDOW, min_samples=BETA_MIN).over("symbol").alias("_my"),
    ).with_columns(
        ((pl.col("_mxy") - pl.col("_mx") * pl.col("_my")) /
         (pl.col("_mxx") - pl.col("_my") ** 2)).alias("beta")
    ).drop("_xy", "_xx", "_mxy", "_mxx", "_mx", "_my")
    del xy

    cols = []
    for h in HORIZONS:
        fwd = (pl.col("lp").shift(-h) - pl.col("lp")).over("symbol")
        fwd_btc = (pl.col("lp_btc").shift(-h) - pl.col("lp_btc")).over("symbol")
        cols += [fwd.alias(f"ret_{h}"), fwd_btc.alias(f"retbtc_{h}")]
    g = g.with_columns(cols)
    out = []
    for h in HORIZONS:
        scale = pl.col("sigma") * np.sqrt(h)
        resid = pl.col(f"ret_{h}") - pl.col("beta") * pl.col(f"retbtc_{h}")
        resid = pl.when(pl.col("symbol") == BTC).then(None).otherwise(resid)
        out += [
            (pl.col(f"ret_{h}") / scale).clip(-Y_CLIP, Y_CLIP).cast(pl.Float32).alias(f"vs_{h}"),
            pl.col(f"ret_{h}").sign().cast(pl.Float32).alias(f"dir_{h}"),
            (resid / scale).clip(-Y_CLIP, Y_CLIP).cast(pl.Float32).alias(f"res_{h}"),
        ]
    g = g.with_columns(out)

    # Controls, all known at the close of t.
    def past(k):
        return ((pl.col("lp") - pl.col("lp").shift(k)).over("symbol") /
                (pl.col("sigma") * np.sqrt(k))).clip(-Y_CLIP, Y_CLIP)
    g = g.with_columns(
        past(1).alias("c_r1"), past(5).alias("c_r5"), past(20).alias("c_r20"), past(60).alias("c_r60"),
        (pl.col("sigma") + 1e-12).log().alias("lsig"),
        (pl.col("lp_btc") - pl.col("lp_btc").shift(20)).over("symbol").alias("btc_r20"),
    )
    g = g.with_columns(zscore("lp").alias("c_zp"), zscore("ldv").alias("c_zdv"),
                       zscore("lsig").alias("c_zvol"))
    keep = (["symbol", "date", "in_univ", "rank", "close", "volume_notional", "sigma", "beta",
             "r1", "btc_r20", "c_r1", "c_r5", "c_r20", "c_r60", "c_zp", "c_zdv", "c_zvol"] +
            [f"ret_{h}" for h in HORIZONS] +
            [f"{t}_{h}" for h in HORIZONS for t in ("vs", "dir", "res")])
    return g.select(keep)


def elasticity(full: pl.DataFrame, g: pl.DataFrame, cols: list[str]) -> list[dict]:
    """Within-contract elasticity of |x| to the price, holding dollar volume fixed:
    log|x[i,t]| = a_i + e_P log P[i,t] + e_V log DV[i,t] + u, on universe days. A column in price
    units has e_P near +1, one in units of the base asset near -1, one in dollars or a ratio near 0."""
    d = full.join(g.select("symbol", "date", "close", "volume_notional", "in_univ"), on=["symbol", "date"])
    d = d.filter(pl.col("in_univ") & (pl.col("close") > 0) & (pl.col("volume_notional") > 0))
    out = []
    for c in cols:
        x = d.select("symbol", pl.col(c).abs().log().alias("lx"), pl.col("close").log().alias("lp"),
                     pl.col("volume_notional").log().alias("lv")).filter(pl.col("lx").is_finite())
        if x.height < 5000:
            continue
        x = x.with_columns([(pl.col(k) - pl.col(k).mean().over("symbol")).alias(k) for k in ("lx", "lp", "lv")])
        X = x.select("lp", "lv").to_numpy()
        y = x["lx"].to_numpy()
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        out.append({"column": c, "e_price": float(b[0]), "e_dv": float(b[1]), "n": x.height})
    return out


def build_dataset(name: str, g: pl.DataFrame):
    frames = []
    for sym in g["symbol"].unique().to_list():
        p = DATA_DIR / "raw" / name / f"{sym}.parquet"
        tail = DATA_DIR / "raw" / name / f"{sym}.tail.parquet"
        parts = [pl.read_parquet(q) for q in (p, tail) if q.exists()]
        parts = [x for x in parts if x.height]
        if not parts:
            continue
        df = pl.concat(parts, how="diagonal_relaxed").unique("time", keep="last")
        df = df.with_columns(pl.col("time").dt.date().alias("date")).drop("time")
        frames.append(df.with_columns(pl.lit(sym).alias("symbol")))
    if not frames:
        return None
    df = pl.concat(frames, how="diagonal_relaxed")
    drop = PRICE_LEVEL.get(name, set())
    num = [c for c, t in df.schema.items()
           if c not in ("symbol", "date") and c not in drop and t.is_numeric()]
    df = df.select("symbol", "date", *[
        pl.when(pl.col(c).cast(pl.Float64).is_finite()).then(pl.col(c).cast(pl.Float64))
        .otherwise(None).alias(c) for c in num])
    df = df.unique(["symbol", "date"], keep="last")
    full = g.select("symbol", "date").join(df, on=["symbol", "date"], how="left").sort("symbol", "date")
    z = full.select("symbol", "date", *[zscore(c) for c in num])
    # Coverage: days with a raw value, per column, kept for the data section.
    cov = full.select([pl.col(c).is_not_null().sum().alias(c) for c in num])
    el = elasticity(full, g, num)
    return z, cov, full, el


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = grid()
    print("grid", g.shape, "universe symbol-days", int(g["in_univ"].sum()))
    t = build_targets(g)
    t.write_parquet(OUT / "targets.parquet")
    print("targets", t.shape)
    coverage = {}
    elasticities = []
    for name in DATASETS:
        res = build_dataset(name, g)
        if res is None:
            print("no data", name)
            continue
        z, cov, full, el = res
        for r in el:
            r["dataset"] = name
        elasticities += el
        z.write_parquet(OUT / f"{name}.parquet")
        # Raw values the portfolio section needs: funding paid, and the quoted spread.
        if name == "funding":
            full.select("symbol", "date", "funding_rate").write_parquet(OUT / "funding_raw.parquet")
        if name == "l1_liquidity":
            full.select("symbol", "date", "spread_bps_avg").write_parquet(OUT / "spread_raw.parquet")
        # First date with data, per column, over universe contracts.
        cols = [c for c in full.columns if c not in ("symbol", "date")]
        first = {c: str(full.filter(pl.col(c).is_not_null())["date"].min()) for c in cols}
        (OUT / f"{name}.first.json").write_text(json.dumps(first))
        coverage[name] = cov.to_dicts()[0]
        print(name, z.shape, flush=True)
    (OUT / "coverage.json").write_text(json.dumps(coverage, indent=1))
    pl.DataFrame(elasticities).write_csv(OUT / "elasticity.csv")


if __name__ == "__main__":
    main()
