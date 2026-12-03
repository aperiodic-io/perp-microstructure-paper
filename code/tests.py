"""Estimate the predictive content of every signal column (Sections III and IV of the paper).

For each column c, target y (vs: volatility-scaled return; dir: sign of return; res: BTC-hedged,
volatility-scaled return) and horizon h, on universe days only:

  ic      mean over contracts of the time-series Pearson correlation corr_t(z[i,t], y[i,t+h])
          (contracts with at least MIN_OBS observations)
  b, t    slope of the pooled regression y[i,t+h] = a_i + b z[i,t] + e with contract fixed
          effects; t uses Driscoll-Kraay standard errors (Bartlett kernel, h + 8 lags), which allow
          for correlation across contracts on the same day and for the overlap of h-day returns
  b_A/B   the same slope in the first (2020-06 to 2023-05) and second (2023-06 to 2026-11) halves
  b_ctrl  the slope with controls for past returns (1, 5, 20, 60 days), the price level, dollar
          volume and volatility (all trailing, known at t)

Writes results/grid.csv, results/years.csv, results/G_vs.npy (daily scores for the bootstrap),
results/corr.csv (average within-sample correlation of the signals).
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
ZWIN = int(os.environ.get("PAPER_ZWIN", "60"))
PANEL = DATA_DIR / ("panel" if ZWIN == 60 else f"panel_z{ZWIN}")
RES = Path(__file__).resolve().parent.parent / ("results" if ZWIN == 60 else f"results/z{ZWIN}")
QUICK = ZWIN != 60   # robustness runs: full-sample estimates only
HORIZONS = [1, 2, 3, 5, 10, 20]
TARGETS = ["vs", "dir", "res"]
MIN_OBS = 180
SPLIT = date(2023, 6, 1)
START, END = date(2020, 6, 1), date(2026, 11, 30)
CONTROLS = ["c_r1", "c_r5", "c_r20", "c_r60", "c_zp", "c_zdv", "c_zvol"]

DATASETS = ["basis", "derivative_price", "flow", "funding", "impact", "l1_imbalance",
            "l1_liquidity", "l1_price", "l2_imbalance", "l2_liquidity", "open_interest", "range",
            "returns", "run_structure", "slippage", "trade_size", "updownticks", "ohlcv"]

# Columns that are the bar's own return: controls for past returns absorb them by construction.
OWN_RETURN = {("derivative_price", "last_price_pct_change"), ("derivative_price", "mark_price_pct_change"),
              ("derivative_price", "index_price_pct_change")}


def lags(h: int) -> int:
    return h + 8


def demean(x, gid, ng):
    s = np.bincount(gid, weights=x, minlength=ng)
    n = np.bincount(gid, minlength=ng)
    return x - (s / np.maximum(n, 1))[gid]


def lrv(g: np.ndarray, L: int) -> float:
    """Sum over t of g_t g_t + 2 * Bartlett-weighted autocovariances (unnormalised)."""
    s = float(g @ g)
    for l in range(1, L + 1):
        s += 2.0 * (1.0 - l / (L + 1.0)) * float(g[l:] @ g[:-l])
    return s


def fe_dk(z, y, sid, did, T, L, C=None):
    """Pooled slope of y on z with contract fixed effects (and optional controls C), and its
    Driscoll-Kraay t-statistic. Returns b, t, n, g0 (daily residual scores over sum z^2), var(b)."""
    ns = sid.max() + 1
    zt, yt = demean(z, sid, ns), demean(y, sid, ns)
    if C is not None:
        Ct = np.column_stack([demean(C[:, j], sid, ns) for j in range(C.shape[1])])
        gam, *_ = np.linalg.lstsq(Ct, zt, rcond=None)
        u = zt - Ct @ gam                                # FWL: z net of the controls
        dl, *_ = np.linalg.lstsq(Ct, yt, rcond=None)
        yt = yt - Ct @ dl
        zt = u
    sxx = float(zt @ zt)
    if sxx <= 0:
        return np.nan, np.nan, len(z), None, np.nan
    b = float(zt @ yt) / sxx
    e = yt - b * zt
    g = np.bincount(did, weights=zt * e, minlength=T)
    S = lrv(g, L)
    t = b / (np.sqrt(S) / sxx) if S > 0 else np.nan
    # Residual scores: their resampled daily sums approximate b* - b, so the bootstrap is centred
    # without the extra noise that b times the daily variation of sum z^2 would add.
    g0 = g / sxx
    return b, t, len(z), g0, S / sxx ** 2


def mean_ic(z, y, sid):
    ns = sid.max() + 1
    n = np.bincount(sid, minlength=ns).astype(float)
    sz, sy = np.bincount(sid, z, ns), np.bincount(sid, y, ns)
    szz, syy, szy = np.bincount(sid, z * z, ns), np.bincount(sid, y * y, ns), np.bincount(sid, z * y, ns)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = szy / n - sz * sy / n ** 2
        vz, vy = szz / n - (sz / n) ** 2, syy / n - (sy / n) ** 2
        r = cov / np.sqrt(vz * vy)
    ok = (n >= MIN_OBS) & np.isfinite(r)
    if ok.sum() < 2:
        return np.nan, np.nan, 0, np.nan
    rr = r[ok]
    # The t-statistic a reader gets by treating the per-contract correlations as independent.
    t_naive = float(rr.mean() / (rr.std(ddof=1) / np.sqrt(len(rr))))
    return float(rr.mean()), float((rr > 0).mean()), int(ok.sum()), t_naive


def main():
    RES.mkdir(parents=True, exist_ok=True)
    tg = pl.read_parquet(PANEL / "targets.parquet").filter(
        pl.col("in_univ") & (pl.col("date") >= START) & (pl.col("date") <= END))
    dates = tg["date"].unique().sort()
    T = len(dates)
    date_index = {d: i for i, d in enumerate(dates.to_list())}
    years = sorted({d.year for d in dates.to_list()})
    print("universe rows", tg.height, "days", T, flush=True)

    # The price path as a signal: past volatility-scaled returns and the price z-score.
    if not QUICK:
        sym_all = tg["symbol"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
        did0 = np.array([date_index[x] for x in tg["date"].to_list()], dtype=np.int64)
        prow = []
        for c in ["c_r1", "c_r5", "c_r20", "c_r60", "c_zp", "c_zdv", "c_zvol"]:
            zc = np.clip(tg[c].to_numpy().astype(np.float64), -3, 3)
            for h in HORIZONS:
                y = tg[f"vs_{h}"].to_numpy().astype(np.float64)
                ok = np.isfinite(zc) & np.isfinite(y)
                _, sid = np.unique(sym_all[ok], return_inverse=True)
                b, t, *_ = fe_dk(zc[ok], y[ok], sid, did0[ok], T, lags(h))
                prow.append(dict(signal=c, h=h, b=b, t=t, n_obs=int(ok.sum())))
        pd.DataFrame(prow).to_csv(RES / "price_signals.csv", index=False, float_format="%.6g")
        print(pd.DataFrame(prow).pivot(index="signal", columns="h", values="t").round(2), flush=True)

    rows, yrows, zcols_all = [], [], []
    G, Gkeys, GC, GCkeys = {}, {}, {}, {}
    zp_frames = []
    for ds in DATASETS:
        p = PANEL / f"{ds}.parquet"
        if not p.exists():
            print("missing", ds)
            continue
        z = pl.read_parquet(p)
        cols = [c for c in z.columns if c not in ("symbol", "date")]
        # First-order autocorrelation of each signal within contracts, on universe days.
        zl = z.sort("symbol", "date").with_columns(
            [pl.col(c).shift(1).over("symbol").alias(f"{c}__lag") for c in cols])
        zl = zl.join(tg.select("symbol", "date"), on=["symbol", "date"], how="inner")
        rho1 = {c: zl.select(pl.corr(c, f"{c}__lag")).item() for c in cols}
        del zl
        keep = ["symbol", "date"] + CONTROLS + [f"{t}_{h}" for t in TARGETS for h in HORIZONS]
        d = tg.select(keep).join(z, on=["symbol", "date"], how="left")
        assert not any(c.endswith("_right") for c in d.columns)
        sym_codes = d["symbol"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
        did_all = np.array([date_index[x] for x in d["date"].to_list()], dtype=np.int64)
        dyear = np.array([x.year for x in d["date"].to_list()])
        is_b = np.array([x >= SPLIT for x in d["date"].to_list()])
        Call = d.select(CONTROLS).to_numpy().astype(np.float64)
        czp = d["c_zp"].to_numpy().astype(np.float64)
        zp_frames.append(d.select("symbol", "date", *[pl.col(c).alias(f"{ds}:{c}") for c in cols]))
        for c in cols:
            zc = d[c].to_numpy().astype(np.float64)
            okz = np.isfinite(zc)
            if okz.sum() < 1000:
                continue
            # Correlation of the signal with the price-level z-score (the unit confound).
            m = okz & np.isfinite(czp)
            corr_zp = float(np.corrcoef(zc[m], czp[m])[0, 1]) if m.sum() > 100 else np.nan
            first = d.filter(pl.col(c).is_not_null())["date"].min()
            for tgt in TARGETS:
                for h in HORIZONS:
                    y = d[f"{tgt}_{h}"].to_numpy().astype(np.float64)
                    ok = okz & np.isfinite(y)
                    if ok.sum() < 1000:
                        continue
                    _, sid = np.unique(sym_codes[ok], return_inverse=True)
                    did = did_all[ok]
                    L = lags(h)
                    ic, pos, nc, t_naive = mean_ic(zc[ok], y[ok], sid)
                    b, t, n, g0, v = fe_dk(zc[ok], y[ok], sid, did, T, L)
                    row = dict(dataset=ds, column=c, target=tgt, h=h, n_obs=n, n_contracts=nc,
                               ic=ic, ic_pos=pos, b=b, t=t, corr_zp=corr_zp, first=str(first),
                               rho1=rho1.get(c), t_naive=t_naive,
                               own_return=(ds, c) in OWN_RETURN)
                    for lab, msk in (() if QUICK else (("A", ~is_b), ("B", is_b))):
                        mm = ok & msk
                        if mm.sum() > 1000:
                            _, s2 = np.unique(sym_codes[mm], return_inverse=True)
                            bb, tt, *_ = fe_dk(zc[mm], y[mm], s2, did_all[mm], T, L)
                            row[f"b_{lab}"], row[f"t_{lab}"] = bb, tt
                            row[f"ic_{lab}"] = mean_ic(zc[mm], y[mm], s2)[0]
                    if tgt in ("vs", "dir", "res"):
                        G.setdefault(tgt, []).append(g0)
                        Gkeys.setdefault(tgt, []).append((ds, c, h, v))
                        mc = ok & np.isfinite(Call).all(1)
                        if mc.sum() > 1000:
                            _, s3 = np.unique(sym_codes[mc], return_inverse=True)
                            bb, tt, _, g0c, vc = fe_dk(zc[mc], y[mc], s3, did_all[mc], T, L, C=Call[mc])
                            row["b_ctrl"], row["t_ctrl"] = bb, tt
                            if g0c is not None:
                                GC.setdefault(tgt, []).append(g0c)
                                GCkeys.setdefault(tgt, []).append((ds, c, h, vc))
                            for lab, msk in (() if QUICK else (("A", ~is_b), ("B", is_b))):
                                m2 = mc & msk
                                if m2.sum() > 1000:
                                    _, s5 = np.unique(sym_codes[m2], return_inverse=True)
                                    bb, tt, *_ = fe_dk(zc[m2], y[m2], s5, did_all[m2], T, L, C=Call[m2])
                                    row[f"b_ctrl_{lab}"], row[f"t_ctrl_{lab}"] = bb, tt
                    if tgt in ("vs", "res"):
                        for yr in ([] if QUICK else years):
                            my = ok & (dyear == yr)
                            if my.sum() > 1000:
                                _, s4 = np.unique(sym_codes[my], return_inverse=True)
                                bb, tt, *_ = fe_dk(zc[my], y[my], s4, did_all[my], T, L)
                                yrows.append(dict(dataset=ds, column=c, target=tgt, h=h, year=yr, b=bb, t=tt,
                                                  n_obs=int(my.sum())))
                    rows.append(row)
            zcols_all.append(f"{ds}:{c}")
        print(ds, len(cols), "columns", flush=True)

    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "grid.csv", index=False, float_format="%.6g")
    pd.DataFrame(yrows).to_csv(RES / "years.csv", index=False, float_format="%.6g")
    if QUICK:
        print("done (robustness run)", len(rows), flush=True)
        return
    for tgt in G:
        np.save(DATA_DIR / f"G_{tgt}.npy", np.vstack(G[tgt]))
        pd.DataFrame(Gkeys[tgt], columns=["dataset", "column", "h", "var_b"]).to_csv(
            DATA_DIR / f"G_{tgt}_keys.csv", index=False)
        np.save(DATA_DIR / f"G_ctrl_{tgt}.npy", np.vstack(GC[tgt]))
        pd.DataFrame(GCkeys[tgt], columns=["dataset", "column", "h", "var_b"]).to_csv(
            DATA_DIR / f"G_ctrl_{tgt}_keys.csv", index=False)
    json.dump({"T": T, "first": str(dates[0]), "last": str(dates[-1])},
              open(RES / "sample.json", "w"))

    # Average correlation between signals on universe days (for the effective number of tests).
    allz = zp_frames[0]
    for f in zp_frames[1:]:
        allz = allz.join(f, on=["symbol", "date"], how="left")
    zdf = allz.drop("symbol", "date").to_pandas()
    zdf.corr(min_periods=5000).to_csv(RES / "corr.csv", float_format="%.4f")
    # The same correlations on the first half only, for the portfolio selection rule, which may not
    # look at the second half.
    allz.filter(pl.col("date") < SPLIT).drop("symbol", "date").to_pandas().corr(min_periods=5000).to_csv(
        RES / "corr_A.csv", float_format="%.4f")
    print("done", len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
