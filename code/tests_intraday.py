"""The tests of Sections III and IV on hourly and five-minute bars.

    python3 tests_intraday.py 1h [processes]
    python3 tests_intraday.py 5m [processes]

Same estimators as tests.py, with these changes for intraday bars:
  * the regression has a fixed effect for each contract and for each bar of the day (UTC), so
    the intraday pattern of returns, volume and volatility cannot pass for predictability
    (two-way demeaning by alternating projections);
  * for each column, the sample is the bars on which the signal, every target and every control
    are observed, so the regressions with and without controls, and all horizons, use the same
    bars (the BTC-hedged target also leaves out the Bitcoin contract itself);
  * Driscoll-Kraay standard errors sum the scores over all contracts and all bars of a day and
    use ceil(h / bars per day) + 8 lags of days, the rule of the daily tests; summing over a day
    absorbs any dependence within the day, which bar-level lags of a few hours would miss;
  * the bootstrap of mtest.py resamples days: the daily sums of the residual scores are stored,
    the same sums the standard errors use, so the bootstrap and the t-statistics agree.
Writes results/<interval>/grid.csv and DATA_DIR/G_[ctrl_]<interval>_<target>.npy.
"""
from __future__ import annotations

import os

# One BLAS thread per worker process: several processes with a full thread pool each slow down.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from intraday import BTC, CONFIG, DATASETS
from tests import lrv

DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
ROOT = Path(__file__).resolve().parent.parent
TARGETS = ["vs", "dir", "res"]
MIN_OBS_IC = 2000
OWN_RETURN = {("derivative_price", "last_price_pct_change"), ("derivative_price", "mark_price_pct_change"),
              ("derivative_price", "index_price_pct_change")}

S: dict = {}   # shared state, set in the parent before the workers fork


def demean2(X, sid, ns, bid, nb):
    """Exact two-way demeaning (contract, bar of day) of the columns of X. Within-contract
    demeaning, then the projection on the bar-of-day dummies net of their contract means, solved
    from the small normal equations; the panel is unbalanced, so one alternating pass would not be
    exact. D'M_cD = diag(n_b) - N' diag(1/n_c) N, with N the contract-by-bar-of-day counts."""
    X = X.copy()
    nc = np.maximum(np.bincount(sid, minlength=ns), 1).astype(np.float64)
    N = np.bincount(sid * nb + bid, minlength=ns * nb).reshape(ns, nb).astype(np.float64)
    A = np.diag(N.sum(0)) - N.T @ (N / nc[:, None])
    Ainv = np.linalg.pinv(A)       # rank nb - 1: the dummies sum to the constant, in the contract FE
    for j in range(X.shape[1]):
        x = X[:, j]
        x -= (np.bincount(sid, x, ns) / nc)[sid]
        g = Ainv @ np.bincount(bid, x, nb)
        gb = g[bid]
        x -= gb - (np.bincount(sid, gb, ns) / nc)[sid]
    return X


def dk(zt, yt, tid, L):
    """Slope, Driscoll-Kraay t-statistic, daily residual scores and variance of the slope. Scores
    are summed over all contracts and all bars of a day, and the long-run variance of the daily sums
    uses L lags of days: the same unit the bootstrap resamples, so the two agree. The bootstrap uses
    the residual scores z*e, whose resampled sums approximate b* - b."""
    sxx = float(zt @ zt)
    b = float(zt @ yt) / sxx
    e = yt - b * zt
    g = np.bincount(S["day_of_t"][tid], weights=zt * e, minlength=S["D"])
    S_ = lrv(g, L)
    t = b / (np.sqrt(S_) / sxx) if S_ > 0 else np.nan
    return b, t, g / sxx, S_ / sxx ** 2


def mean_ic_all(z, Y, sid):
    """Mean over contracts of corr(z, y) for each column of Y, contracts with MIN_OBS_IC bars."""
    ns = sid.max() + 1
    n = np.bincount(sid, minlength=ns).astype(float)
    ok = n >= MIN_OBS_IC
    sz, szz = np.bincount(sid, z, ns), np.bincount(sid, z * z, ns)
    vz = szz / n - (sz / n) ** 2
    out = []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        sy, syy, szy = np.bincount(sid, y, ns), np.bincount(sid, y * y, ns), np.bincount(sid, z * y, ns)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (szy / n - sz * sy / n ** 2) / np.sqrt(vz * (syy / n - (sy / n) ** 2))
        m = ok & np.isfinite(r)
        out.append((float(r[m].mean()) if m.any() else np.nan, int(m.sum()),
                    float(r[m].mean() / (r[m].std(ddof=1) / np.sqrt(m.sum()))) if m.sum() > 2 else np.nan))
    return out


def run_column(ds, name, zc):
    c = S["c"]
    H = c["horizons"]
    B = c["bars_per_day"]
    okz = np.isfinite(zc)
    rows, Gs = [], []
    for fam, tgts in (("main", ["vs", "dir"]), ("res", ["res"])):
        ycols = [f"{t}_{h}" for t in tgts for h in H]
        Y = S["Y"][fam]
        mask = okz & S["mask"][fam]
        if mask.sum() < S["min_obs"]:
            continue
        for part, pm in (("full", mask), ("A", mask & ~S["is_b"]), ("B", mask & S["is_b"])):
            _, sid = np.unique(S["sid"][pm], return_inverse=True)
            _, bid = np.unique(S["bid"][pm], return_inverse=True)
            ns, nb = sid.max() + 1, bid.max() + 1
            tid = S["tid"][pm]
            M = np.column_stack([zc[pm], Y[pm], S["C"][pm]])
            Mt = demean2(M, sid, ns, bid, nb)
            zt, Yt, Ct = Mt[:, 0], Mt[:, 1:1 + len(ycols)], Mt[:, 1 + len(ycols):]
            # Partial out the controls (Frisch-Waugh-Lovell).
            CtC = Ct.T @ Ct
            zr = zt - Ct @ np.linalg.solve(CtC, Ct.T @ zt)
            Yr = Yt - Ct @ np.linalg.solve(CtC, Ct.T @ Yt)
            del Mt, M
            ics = mean_ic_all(zc[pm], Y[pm], sid) if part == "full" else None
            for j, yc in enumerate(ycols):
                tgt, h = yc.split("_")
                h = int(h)
                L = -(-h // B) + 8    # days spanned by the horizon, plus eight, as on daily bars
                b, t, g0, v = dk(zt, Yt[:, j], tid, L)
                bc, tc, g0c, vc = dk(zr, Yr[:, j], tid, L)
                key = (ds, name, tgt, h)
                if part == "full":
                    ic, nc, tn = ics[j]
                    rows.append(dict(dataset=ds, column=name, target=tgt, h=h, n_obs=int(pm.sum()), n_contracts=nc,
                                     ic=ic, t_naive=tn, b=b, t=t, b_ctrl=bc, t_ctrl=tc,
                                     own_return=(ds, name) in OWN_RETURN))
                    Gs.append((key, g0, v, g0c, vc))
                else:
                    r = next(x for x in rows if (x["dataset"], x["column"], x["target"], x["h"]) == key)
                    r[f"b_{part}"], r[f"t_{part}"], r[f"b_ctrl_{part}"], r[f"t_ctrl_{part}"] = b, t, bc, tc
    return rows, Gs


def _col_task(args):
    ds, name, zc = args
    return run_column(ds, name, zc.astype(np.float64))


def dataset_columns(ds):
    """Signal columns of one dataset, aligned to the base rows (read in the parent: polars must not
    run in forked workers)."""
    files = S["files"]
    cols = sorted({k for f in files for k in pl.read_parquet_schema(f) if k.startswith(f"{ds}:")})
    if not cols:
        return []
    frames = []
    for f in files:
        sch = pl.read_parquet_schema(f)
        frames.append(pl.read_parquet(f, columns=["symbol", "time"] + [k for k in cols if k in sch]))
    sig = pl.concat(frames, how="diagonal_relaxed")
    d = S["keys"].join(sig, on=["symbol", "time"], how="left")
    assert d.height == S["keys"].height
    out = []
    for col in cols:
        zc = d[col].to_numpy().astype(np.float32)
        if np.isfinite(zc).sum() >= S["min_obs"]:
            out.append((ds, col.split(":", 1)[1], zc))
    return out


def main(iv: str, procs: int):
    c = CONFIG[iv]
    B = c["bars_per_day"]
    res_dir = ROOT / "results" / iv
    res_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((DATA_DIR / f"panel_{iv}").glob("*.parquet"))
    H = c["horizons"]
    controls = [f"c_p{k}" for k in c["past"]] + ["c_zp", "c_zdv", "c_zvol"]
    ycols = [f"{t}_{h}" for t in TARGETS for h in H]
    base = pl.concat([pl.read_parquet(f, columns=["symbol", "time", "date", "bod", "sigma"] + ycols + controls)
                      for f in files], how="vertical_relaxed")
    base = base.filter((pl.col("date") >= c["start"]) & (pl.col("date") <= c["end"])).sort("symbol", "time")
    times = base["time"].unique().sort()
    days = base["date"].unique().sort()
    base = base.join(pl.DataFrame({"time": times, "tid": np.arange(len(times))}), on="time") \
               .join(pl.DataFrame({"date": days, "did": np.arange(len(days))}), on="date").sort("symbol", "time")
    T, D = len(times), len(days)
    tid = base["tid"].to_numpy().astype(np.int64)
    day_of_t = np.zeros(T, dtype=np.int64)
    day_of_t[tid] = base["did"].to_numpy()
    C = base.select(controls).to_numpy().astype(np.float64)
    Ymain = base.select([f"{t}_{h}" for t in ("vs", "dir") for h in H]).to_numpy().astype(np.float64)
    Yres = base.select([f"res_{h}" for h in H]).to_numpy().astype(np.float64)
    okC = np.isfinite(C).all(1)
    not_btc = (base["symbol"] != BTC).to_numpy()
    S.update(c=c, T=T, D=D, files=files, day_of_t=day_of_t,
             tid=tid, sid=base["symbol"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64),
             bid=base["bod"].to_numpy().astype(np.int64), is_b=(base["date"] >= c["split"]).to_numpy(), C=C,
             Y={"main": Ymain, "res": Yres},
             mask={"main": okC & np.isfinite(Ymain).all(1), "res": okC & np.isfinite(Yres).all(1) & not_btc},
             keys=base.select("symbol", "time"))
    # A column needs 20,000 usable bars, or half the sample when the sample is smaller (daily bars).
    S["min_obs"] = min(20000, base.height // 2)
    print(iv, "rows", base.height, "bars", T, "days", D, flush=True)
    # keys must be sorted the same way as the arrays: base is sorted by symbol and time.
    S["keys"] = base.select("symbol", "time")
    rows, Gs = [], []
    with get_context("fork").Pool(procs) as pool:
        for ds in DATASETS:
            tasks = dataset_columns(ds)
            for r, g in pool.imap_unordered(_col_task, tasks):
                rows += r
                Gs += g
            print(iv, ds, len(tasks), "columns", flush=True)
    grid = pd.DataFrame(rows).sort_values(["dataset", "column", "target", "h"]).reset_index(drop=True)
    grid.to_csv(res_dir / "grid.csv", index=False, float_format="%.6g")
    order = {k: i for i, k in enumerate(zip(grid.dataset, grid.column, grid.target, grid.h))}
    Gs.sort(key=lambda x: order[x[0]])
    for tgt in TARGETS:
        sel = [g for g in Gs if g[0][2] == tgt]
        keys = pd.DataFrame([(k[0], k[1], k[3], v) for k, _, v, _, _ in sel], columns=["dataset", "column", "h", "var_b"])
        np.save(DATA_DIR / f"G_{iv}_{tgt}.npy", np.vstack([g[1] for g in sel]))
        keys.to_csv(DATA_DIR / f"G_{iv}_{tgt}_keys.csv", index=False)
        keys_c = pd.DataFrame([(k[0], k[1], k[3], vc) for k, _, _, _, vc in sel], columns=["dataset", "column", "h", "var_b"])
        np.save(DATA_DIR / f"G_ctrl_{iv}_{tgt}.npy", np.vstack([g[3] for g in sel]))
        keys_c.to_csv(DATA_DIR / f"G_ctrl_{iv}_{tgt}_keys.csv", index=False)
    json.dump({"rows": base.height, "bars": T, "days": D, "contracts": int(base["symbol"].n_unique()),
               "first": str(days[0]), "last": str(days[-1]),
               "sigma_median": float(base["sigma"].median())}, open(res_dir / "sample.json", "w"), indent=1)
    print(iv, "done", len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
