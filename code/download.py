"""Download the daily bars the paper uses, from the public Aperiodic API.

Stage 1 (`--stage ohlcv`): OHLCV for every crypto USDT-margined perpetual Binance has listed,
delisted contracts included, so the daily top-100 universe can be ranked without survivorship.
Stage 2 (`--stage rest`): the other 18 datasets for every contract that enters the universe
(`universe.py` writes the list).

Each (dataset, contract) is one parquet file under DATA_DIR/raw/<dataset>/<symbol>.parquet.
The run is resumable: a file that exists is skipped. An empty response writes an empty marker.

    export APERIODIC_API_KEY=...   # a key whose plan covers the full history
    python3 download.py --stage ohlcv
    python3 universe.py
    python3 download.py --stage rest
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import date
from io import BytesIO
from pathlib import Path

import httpx
import polars as pl

BASE = "https://aperiodic.io/api/v1"
DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
START, END = date(2019, 9, 1), date(2026, 11, 30)
EXCHANGE = "binance-futures"

TRADE = ["flow", "trade_size", "range", "impact", "updownticks", "run_structure", "returns",
         "slippage", "vtwap", "l1_price", "l1_imbalance", "l1_liquidity", "l2_imbalance",
         "l2_liquidity"]
DERIV = ["basis", "funding", "open_interest", "derivative_price"]
ALL_REST = TRADE + DERIV  # with ohlcv, the 19 datasets

# Contracts that are not a single crypto asset: stablecoins and Binance composite indices.
EXCLUDE = {"perpetual-USDC-USDT:USDT", "perpetual-BTCDOM-USDT:USDT", "perpetual-DEFI-USDT:USDT",
           "perpetual-FOOTBALL-USDT:USDT", "perpetual-BLUEBIRD-USDT:USDT",
           "perpetual-FDUSD-USDT:USDT", "perpetual-USDP-USDT:USDT", "perpetual-TUSD-USDT:USDT",
           "perpetual-USDE-USDT:USDT", "perpetual-USD1-USDT:USDT", "perpetual-BUSD-USDT:USDT"}


def crypto_perps(key: str) -> list[str]:
    r = httpx.get(f"{BASE}/metadata/symbols", params={"exchange": EXCHANGE},
                  headers={"X-API-KEY": key}, timeout=60)
    r.raise_for_status()
    d = r.json()
    cls = {a["symbol"]: a["asset_class"] for a in d["assets"]}
    out = [s for s in d["symbols"]
           if s.startswith("perpetual-") and s.endswith("-USDT:USDT")
           and cls.get(s) in ("crypto", None) and s not in EXCLUDE]
    return sorted(out)


WINDOWS: dict[str, tuple[str, str]] = {}
INTERVAL = "1d"


def raw_dir(dataset: str) -> Path:
    """Daily bars live in raw/, intraday bars in raw_<interval>/."""
    return DATA_DIR / ("raw" if INTERVAL == "1d" else f"raw_{INTERVAL}") / dataset


async def list_files(client, key, dataset, symbol):
    start, end = WINDOWS.get(symbol, (START.isoformat(), END.isoformat()))
    if CLIP[0]:
        start = max(start, CLIP[0])
    if CLIP[1]:
        end = min(end, CLIP[1])
    params = {"timestamp": "exchange", "interval": INTERVAL, "exchange": EXCHANGE, "symbol": symbol,
              "start_date": start, "end_date": end}
    for attempt in range(6):
        try:
            r = await client.get(f"{BASE}/data/{dataset}", params=params,
                                 headers={"X-API-KEY": key}, timeout=120)
            if r.status_code == 404:
                return []
            if r.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError("retry", request=r.request, response=r)
            r.raise_for_status()
            return r.json().get("files", [])
        except (httpx.HTTPError, json.JSONDecodeError):
            await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"listing failed: {dataset} {symbol}")


async def get_file(client, sem, f):
    async with sem:
        for attempt in range(6):
            try:
                r = await client.get(f["url"], timeout=120, follow_redirects=True)
                r.raise_for_status()
                return (f["year"], f["month"], f.get("day") or 0), r.content
            except httpx.HTTPError:
                await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"download failed: {f['year']}-{f['month']}-{f.get('day')}")


SUFFIX = ""
CLIP = (None, None)   # (start, end) iso dates that bound every request when set


async def one(client, sem, key, dataset, symbol, stats):
    out = raw_dir(dataset) / f"{symbol}{SUFFIX}.parquet"
    if out.exists():
        return
    if SUFFIX == ".tail":
        main_file = raw_dir(dataset) / f"{symbol}.parquet"
        if main_file.exists():
            m = pl.read_parquet(main_file, columns=["time"]) if pl.read_parquet_schema(main_file) else None
            if m is not None and m.height and m["time"].max().date().isoformat() >= CLIP[0]:
                return  # the main file already holds the tail
    start, end = WINDOWS.get(symbol, (START.isoformat(), END.isoformat()))
    if CLIP[0]:
        start = max(start, CLIP[0])
    if CLIP[1]:
        end = min(end, CLIP[1])
    if start > end:
        return
    files = await list_files(client, key, dataset, symbol)
    if not files:
        pl.DataFrame().write_parquet(out)
        stats["empty"] += 1
        return
    got = await asyncio.gather(*(get_file(client, sem, f) for f in files))
    got.sort(key=lambda x: x[0])
    frames = [pl.read_parquet(BytesIO(b)) for _, b in got if b]
    frames = [f for f in frames if f.height]
    if not frames:
        pl.DataFrame().write_parquet(out)
        stats["empty"] += 1
        return
    df = pl.concat(frames, how="diagonal_relaxed").unique("time", keep="last").sort("time")
    tmp = out.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.rename(out)
    stats["files"] += len(files)
    stats["done"] += 1


async def run(jobs, key, workers=12, file_conc=96, http2=False):
    sem = asyncio.Semaphore(file_conc)
    if http2:   # many streams over a few connections: the proxy limits connections, not streams
        limits = httpx.Limits(max_connections=8, max_keepalive_connections=8)
    else:
        limits = httpx.Limits(max_connections=file_conc + workers, max_keepalive_connections=file_conc)
    stats = {"done": 0, "empty": 0, "files": 0, "failed": 0}
    queue: asyncio.Queue = asyncio.Queue()
    for j in jobs:
        queue.put_nowait(j)
    t0 = time.time()
    total = len(jobs)

    async with httpx.AsyncClient(limits=limits, http2=http2) as client:
        async def worker():
            while True:
                try:
                    dataset, symbol = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    await one(client, sem, key, dataset, symbol, stats)
                except Exception as e:  # logged, retried on the next run
                    stats["failed"] += 1
                    print(f"FAIL {dataset} {symbol}: {e}", flush=True)
                n = stats["done"] + stats["empty"] + stats["failed"]
                if n % 25 == 0:
                    el = time.time() - t0
                    print(f"{n}/{total} jobs, {stats['files']} files, {el/60:.1f} min, "
                          f"{stats['files']/max(el,1):.0f} files/s, {stats}", flush=True)
        await asyncio.gather(*(worker() for _ in range(workers)))
    print("finished", stats, f"{(time.time()-t0)/60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ohlcv", "rest", "windows"], required=True,
                    help="windows: every dataset, OHLCV included, for the contracts and date windows in "
                         "DATA_DIR/windows_<interval>.json (intraday.py writes it)")
    ap.add_argument("--interval", default="1d", help="bar interval: 1d, 1h or 5m")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    ap.add_argument("--part", choices=["all", "monthly", "tail"], default="all",
                    help="monthly: through 2026-07-31 (one file a month); tail: 2026-08-01 on "
                         "(one file a day), written beside the main file as <symbol>.tail.parquet")
    ap.add_argument("--http2", action="store_true")
    ap.add_argument("--workers", type=int, default=8, help="jobs in flight (each starts with one listing call)")
    ap.add_argument("--conc", type=int, default=48, help="concurrent file downloads; the "
                    "session's egress proxy refuses connections well before 200")
    a = ap.parse_args()
    global SUFFIX, CLIP, INTERVAL
    INTERVAL = a.interval
    if a.part == "monthly":
        CLIP = (None, "2026-07-31")
    elif a.part == "tail":
        CLIP, SUFFIX = ("2026-08-01", None), ".tail"
    key = os.environ.get("APERIODIC_API_KEY")
    if not key:
        sys.exit("APERIODIC_API_KEY is not set")
    if a.stage == "ohlcv":
        syms = crypto_perps(key)
        (DATA_DIR).mkdir(parents=True, exist_ok=True)
        (DATA_DIR / "all_crypto_perps.json").write_text(json.dumps(syms, indent=0))
        datasets = ["ohlcv"]
    elif a.stage == "windows":
        win = json.loads((DATA_DIR / f"windows_{INTERVAL}.json").read_text())
        syms = list(win)
        WINDOWS.update({k: tuple(v) for k, v in win.items()})
        datasets = a.datasets or (["ohlcv"] + [d for d in ALL_REST if d != "vtwap"])
    else:
        syms = json.loads((DATA_DIR / "universe_symbols.json").read_text())
        datasets = a.datasets or ALL_REST
        # Request each contract only around its time in the universe: 100 days before its first
        # universe day (the z-score needs 60 prior days) to 30 days after its last.
        import polars as _pl
        from datetime import timedelta
        w = (_pl.read_parquet(DATA_DIR / "universe.parquet").filter("in_univ")
             .group_by("symbol").agg(_pl.col("date").min().alias("a"), _pl.col("date").max().alias("b")))
        for sym, a0, b0 in w.iter_rows():
            WINDOWS[sym] = (max(a0 - timedelta(days=100), START).isoformat(),
                            min(b0 + timedelta(days=30), END).isoformat())
    for d in datasets:
        raw_dir(d).mkdir(parents=True, exist_ok=True)
    # Interleave datasets so a partial run still covers every dataset for the first symbols.
    jobs = [(d, s) for s in syms for d in datasets]
    i, n = map(int, a.shard.split("/"))
    jobs = jobs[i::n]
    print(f"{len(syms)} symbols x {len(datasets)} datasets = {len(jobs)} jobs", flush=True)
    asyncio.run(run(jobs, key, workers=a.workers, file_conc=a.conc, http2=a.http2))


if __name__ == "__main__":
    main()
