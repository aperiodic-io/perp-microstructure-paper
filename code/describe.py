"""Descriptive statistics for the data section (Table I and Figure 1).

Writes results/table1.csv (by calendar year) and results/universe_daily.csv (per day: contracts
in the universe, total dollar volume, and the lowest trailing 30-day average daily dollar volume
of a universe contract).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import polars as pl

DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
RES = Path(__file__).resolve().parent.parent / "results"


def main():
    RES.mkdir(parents=True, exist_ok=True)
    tg = pl.read_parquet(DATA_DIR / "panel" / "targets.parquet")
    u = tg.filter("in_univ")
    daily = u.group_by("date").agg(
        pl.len().alias("n"),
        pl.col("volume_notional").sum().alias("dv_total"),
        pl.col("volume_notional").median().alias("dv_median"),
    ).sort("date")
    uni = pl.read_parquet(DATA_DIR / "universe.parquet").sort("symbol", "date")
    # dv30 sums the last 30 calendar days of a contract's data, so in its first 30 days it covers
    # fewer days. The average divides by the number of days covered, not by 30; otherwise a new
    # listing shows a fraction of its true volume and the series saw-tooths while the universe
    # takes every listed contract (before June 2021).
    uni = uni.with_columns(
        (pl.col("dv30") / pl.int_range(1, pl.len() + 1).over("symbol").clip(upper_bound=30)).alias("dv_avg"))
    cut = uni.filter("in_univ").group_by("date").agg(pl.col("dv_avg").min().alias("dv_avg_min"))
    listed = uni.group_by("date").agg(pl.len().alias("n_listed"))
    daily = daily.join(cut, on="date").join(listed, on="date").sort("date")
    daily.write_csv(RES / "universe_daily.csv")

    btc_share = u.group_by("date").agg(
        (pl.col("volume_notional").filter(pl.col("symbol") == "perpetual-BTC-USDT:USDT").sum() /
         pl.col("volume_notional").sum()).alias("btc_share"))
    y = u.with_columns(pl.col("date").dt.year().alias("year"))
    t1 = y.group_by("year").agg(
        pl.col("date").n_unique().alias("days"),
        pl.col("symbol").n_unique().alias("contracts"),
        (pl.len() / pl.col("date").n_unique()).alias("contracts_per_day"),
        (pl.col("volume_notional").median() / 1e6).alias("dv_median_musd"),
        (pl.col("r1").mean() * 1e4).alias("ret_mean_bps"),
        (pl.col("r1").std() * 1e2).alias("ret_sd_pct"),
        (pl.col("sigma").median() * 1e2).alias("sigma_median_pct"),
        pl.col("beta").median().alias("beta_median"),
    ).sort("year")
    t1 = t1.join(daily.with_columns(pl.col("date").dt.year().alias("year")).group_by("year").agg(
        (pl.col("dv_total").mean() / 1e9).alias("dv_total_busd"),
        (pl.col("dv_avg_min").median() / 1e6).alias("dv_avg_min_musd")), on="year")
    t1 = t1.join(btc_share.with_columns(pl.col("date").dt.year().alias("year")).group_by("year")
                 .agg(pl.col("btc_share").mean()), on="year").sort("year")
    full = u.select(
        pl.lit(0).alias("year"), pl.col("date").n_unique().alias("days"),
        pl.col("symbol").n_unique().alias("contracts"),
        (pl.len() / pl.col("date").n_unique()).alias("contracts_per_day"),
        (pl.col("volume_notional").median() / 1e6).alias("dv_median_musd"),
        (pl.col("r1").mean() * 1e4).alias("ret_mean_bps"), (pl.col("r1").std() * 1e2).alias("ret_sd_pct"),
        (pl.col("sigma").median() * 1e2).alias("sigma_median_pct"), pl.col("beta").median().alias("beta_median"))
    full = full.with_columns(
        pl.lit(daily["dv_total"].mean() / 1e9).alias("dv_total_busd"),
        pl.lit(daily["dv_avg_min"].median() / 1e6).alias("dv_avg_min_musd"),
        pl.lit(btc_share["btc_share"].mean()).alias("btc_share"))
    t1 = pl.concat([t1, full.select(t1.columns)], how="vertical_relaxed")
    t1.write_csv(RES / "table1.csv", float_precision=4)
    print(t1)

    # Delistings inside the sample: contracts whose last bar falls before the sample end.
    last = pl.read_parquet(DATA_DIR / "prices.parquet").filter(pl.col("close").is_not_null()).group_by(
        "symbol").agg(pl.col("date").max().alias("last"))
    members = set(u["symbol"].unique().to_list())
    dl = last.filter(pl.col("symbol").is_in(members) & (pl.col("last") < pl.date(2026, 11, 30)))
    # Share of one-day volatility-scaled returns that the clip at +/-4 binds.
    clip_share = u.filter(pl.col("sigma").is_not_null() & pl.col("ret_1").is_not_null()).select(
        ((pl.col("ret_1") / pl.col("sigma")).abs() > 4).mean()).item()
    # Quoted half-spread on universe days, the cost benchmark of Section V.
    sp = pl.read_parquet(DATA_DIR / "panel" / "spread_raw.parquet").join(
        u.select("symbol", "date"), on=["symbol", "date"], how="inner")
    half = (sp["spread_bps_avg"] / 2).drop_nulls()
    # Where each contract's data begin: the interface's history starts on the first of a month,
    # which can be weeks or months after the listing (Section I).
    first = uni.group_by("symbol").agg(pl.col("date").min().alias("first")).filter(
        pl.col("symbol").is_in(members))
    first_of_month = int(first.filter(pl.col("first").dt.day() == 1).height)
    first_of = {s.split("-")[1]: str(first.filter(pl.col("symbol") == s)["first"].item())
                for s in ("perpetual-ARB-USDT:USDT", "perpetual-1000PEPE-USDT:USDT")}
    json.dump({"contracts": len(members), "first_of_month": first_of_month, "first_bar": first_of, "delisted_in_sample": dl.height, "y_clip_share_1d": clip_share,
               "half_spread_bps_median": float(half.median()), "half_spread_bps_p75": float(half.quantile(0.75)),
               "sigma_median": u["sigma"].median(),
               "universe_rows": u.height, "days": daily.height,
               "first_full_100": str(daily.filter(pl.col("n") >= 100)["date"].min())},
              open(RES / "universe.json", "w"), indent=1)


if __name__ == "__main__":
    main()
