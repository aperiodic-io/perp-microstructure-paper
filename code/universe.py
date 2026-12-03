"""Build the daily universe: the 100 crypto USDT perpetuals with the largest trailing 30-day
dollar volume, ranked at each daily close with information available at that close.

Reads DATA_DIR/raw/ohlcv/*.parquet (download.py --stage ohlcv). Writes
  DATA_DIR/prices.parquet          symbol, date, close, volume_notional (complete daily grid)
  DATA_DIR/universe.parquet        symbol, date, dv30, rank, in_univ
  DATA_DIR/universe_symbols.json   every symbol that is ever in the universe, largest first
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import polars as pl

DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
SAMPLE_START = date(2020, 6, 1)
SAMPLE_END = date(2026, 11, 30)
TOP_N = 100
DV_WINDOW = 30


def load_ohlcv() -> pl.DataFrame:
    frames = []
    for p in sorted((DATA_DIR / "raw" / "ohlcv").glob("*.parquet")):
        df = pl.read_parquet(p)
        if df.height == 0:
            continue
        sym = p.name[: -len(".parquet")]
        frames.append(df.select(
            pl.lit(sym).alias("symbol"),
            pl.col("time").dt.date().alias("date"),
            pl.col("close").cast(pl.Float64),
            pl.col("volume_notional").cast(pl.Float64),
        ))
    return pl.concat(frames)


def complete_grid(df: pl.DataFrame) -> pl.DataFrame:
    """One row per symbol and calendar day between its first and last bar. A day with no bar
    keeps a null close and zero volume, so the trailing volume sum counts it as inactive."""
    span = df.group_by("symbol").agg(pl.col("date").min().alias("d0"), pl.col("date").max().alias("d1"))
    grid = span.select(
        "symbol", pl.date_ranges("d0", "d1", "1d").alias("date")
    ).explode("date")
    out = grid.join(df, on=["symbol", "date"], how="left").with_columns(
        pl.col("volume_notional").fill_null(0.0)
    )
    return out.sort("symbol", "date")


def main():
    raw = load_ohlcv()
    print("ohlcv rows", raw.height, "symbols", raw["symbol"].n_unique())
    prices = complete_grid(raw)
    missing = prices.filter(pl.col("close").is_null()).height
    print("grid rows", prices.height, "days with no bar", missing)
    prices.write_parquet(DATA_DIR / "prices.parquet")

    uni = prices.with_columns(
        pl.col("volume_notional").rolling_sum(DV_WINDOW, min_samples=1).over("symbol").alias("dv30")
    ).filter(pl.col("close").is_not_null())
    uni = uni.with_columns(
        pl.col("dv30").rank("ordinal", descending=True).over("date").alias("rank")
    ).with_columns(
        ((pl.col("rank") <= TOP_N) & (pl.col("date") >= SAMPLE_START) & (pl.col("date") <= SAMPLE_END))
        .alias("in_univ")
    ).select("symbol", "date", "dv30", "rank", "in_univ")
    uni.write_parquet(DATA_DIR / "universe.parquet")

    members = (uni.filter("in_univ").group_by("symbol").agg(pl.len().alias("days"))
               .join(prices.group_by("symbol").agg(pl.col("volume_notional").sum().alias("dv")), on="symbol")
               .sort("dv", descending=True))
    print("symbols ever in the universe", members.height,
          "symbol-days", int(members["days"].sum()))
    (DATA_DIR / "universe_symbols.json").write_text(json.dumps(members["symbol"].to_list(), indent=0))


if __name__ == "__main__":
    main()
