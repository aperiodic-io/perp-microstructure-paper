"""Time-series portfolios built on single signals and on a composite (Section V of the paper).

For a signal k with sign s_k (taken from the first half of the sample only) and holding period
h, the position in contract i formed at the close of day t is

    w[i,t] = s_k * clip(u[i,t], -1, 1) * sigma_target / sigma[i,t]      (capped at 3 in size)

where u is the z-score net of the controls of Section II (past returns, price level, dollar
volume, volatility), with projection coefficients estimated on the first half only, pooled across
contracts (a contract that enters later has no first-half mean of its own).

for contracts in the universe at t, and zero otherwise, divided by N_t, the number of such
contracts that day (a hedged book leaves out Bitcoin, which it uses as the hedge). Following
Jegadeesh and Titman (1993), the book holds h overlapping cohorts, each with 1/h of the capital, so
the position on day t is the average of the positions formed on days t-h+1 ... t. The return on day
t+1 is sum_i wbar[i,t] * R[i,t+1] with R the simple return from close to close. Turnover is
sum_i |wbar[i,t] - wbar[i,t-1]| per day. A hedged book also sells sum_i beta[i,t] wbar[i,t] of the
Bitcoin contract; that hedge counts in turnover, gross exposure and funding.

Funding: a long position pays funding. The daily funding rate is approximated by three times the
last funding rate observed in the day (8-hour settlement); contracts that settle every four hours
pay more, so this understates the funding paid on them.

Writes results/portfolios.csv (summary statistics) and results/portfolio_returns.parquet.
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
PANEL = DATA_DIR / "panel"
RES = Path(__file__).resolve().parent.parent / "results"
START, END, SPLIT = date(2020, 6, 1), date(2026, 11, 30), date(2023, 6, 1)
SIGMA_TARGET = 0.02          # 2% a day, about 38% a year
CAP = 3.0
NW_LAGS = 10
CONTROLS = ["c_r1", "c_r5", "c_r20", "c_r60", "c_zp", "c_zdv", "c_zvol"]


def residualize(sig: np.ndarray, base, isB: np.ndarray) -> np.ndarray:
    """The part of the signal that the price-based controls do not explain. The projection
    coefficients come from universe days in the first half only, so the second half is untouched.
    The residual is rescaled to unit standard deviation (first half)."""
    C = np.stack([base[c] for c in CONTROLS], axis=-1)
    ok = base["univ"] & np.isfinite(sig) & np.isfinite(C).all(-1)
    fit = ok & ~isB[:, None]
    X = np.column_stack([np.ones(fit.sum()), C[fit]])
    gam, *_ = np.linalg.lstsq(X, sig[fit], rcond=None)
    u = sig - (gam[0] + (np.nan_to_num(C) @ gam[1:]))
    u = np.where(ok, u, np.nan)
    return u / np.nanstd(u[fit])


def nw_t(x: np.ndarray, L: int = NW_LAGS) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    e = x - x.mean()
    s = e @ e
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l])
    return float(x.mean() / np.sqrt(s / n / n))


def wide(df: pl.DataFrame, col: str, syms, dates) -> np.ndarray:
    p = df.select("date", "symbol", col).pivot(on="symbol", index="date", values=col)
    p = p.to_pandas().set_index("date").reindex(index=dates, columns=syms)
    return p.to_numpy(dtype=np.float64)


def load_base():
    tg = pl.read_parquet(PANEL / "targets.parquet").filter(
        (pl.col("date") >= START) & (pl.col("date") <= END))
    syms = sorted(tg["symbol"].unique().to_list())
    dates = pd.Index(sorted(tg["date"].unique().to_list()))
    base = {
        "univ": wide(tg.with_columns(pl.col("in_univ").cast(pl.Float64)), "in_univ", syms, dates),
        "sigma": wide(tg, "sigma", syms, dates),
        "ret1": wide(tg.with_columns((pl.col("ret_1").exp() - 1).alias("R")), "R", syms, dates),
    }
    for c in CONTROLS:
        base[c] = wide(tg, c, syms, dates)
    fz = pl.read_parquet(PANEL / "funding_raw.parquet") if (PANEL / "funding_raw.parquet").exists() else None
    if fz is not None:
        fz = fz.filter((pl.col("date") >= START) & (pl.col("date") <= END))
        f = wide(fz, "funding_rate", syms, dates) * 3.0
        # Funding paid over day t+1 is the rate observed in day t+1.
        base["fund_next"] = np.vstack([f[1:], np.full((1, f.shape[1]), np.nan)])
    base["beta"] = wide(tg, "beta", syms, dates)
    btc = "perpetual-BTC-USDT:USDT"
    base["btc"] = syms.index(btc)
    rb = base["ret1"][:, base["btc"]]
    # BTC-hedged next-day return: the contract's return less its beta (known at t) times BTC's.
    base["ret1_h"] = base["ret1"] - np.nan_to_num(base["beta"]) * rb[:, None]
    base["univ"] = np.nan_to_num(base["univ"]) > 0
    # Return over day t+1 sits on row t (ret_1 is the forward return).
    return syms, dates, base


def weights(sig: np.ndarray, base, h: int, sign: float, hedged: bool = False) -> np.ndarray:
    """Positions as fractions of the book. Each eligible contract gets 1/N_t of the book, N_t the
    number of eligible contracts that day; a hedged book leaves out Bitcoin, which hedges the rest."""
    elig = base["univ"].copy()
    if hedged:
        elig[:, base["btc"]] = False
    n = np.maximum(elig.sum(1, keepdims=True), 1)
    w = sign * np.clip(sig, -1, 1) * SIGMA_TARGET / base["sigma"]
    w = np.clip(w, -CAP, CAP)
    w = np.where(elig & np.isfinite(w), w, 0.0) / n
    if h == 1:
        return w
    c = np.cumsum(np.vstack([np.zeros((1, w.shape[1])), w]), axis=0)
    out = (c[h:] - c[:-h]) / h
    return np.vstack([np.cumsum(w[: h - 1], axis=0) / h, out])


def run(w: np.ndarray, base, hedged: bool = False) -> pd.DataFrame:
    R = np.nan_to_num(base["ret1_h" if hedged else "ret1"])   # missing (delisted) next-day return counts as 0
    F = np.nan_to_num(base.get("fund_next", np.zeros_like(w)))
    gross = (w * R).sum(1)
    to = np.abs(np.diff(np.vstack([np.zeros((1, w.shape[1])), w]), axis=0)).sum(1)
    fund = (w * F).sum(1)
    gexp = np.abs(w).sum(1)
    if hedged:   # the hedge is a short of hb in the Bitcoin contract: it trades and pays funding too
        hb = (w * np.nan_to_num(base["beta"])).sum(1)
        to = to + np.abs(np.diff(np.concatenate([[0.0], hb])))
        fund = fund - hb * F[:, base["btc"]]
        gexp = gexp + np.abs(hb)
    return pd.DataFrame({"gross": gross, "turnover": to, "funding": fund, "gross_exposure": gexp})


def summary(df: pd.DataFrame, mask) -> dict:
    d = df[mask]
    g = d.gross.values
    ann = 365.0
    out = {
        "days": int(mask.sum()),
        "mean_ann": float(g.mean() * ann), "vol_ann": float(g.std() * np.sqrt(ann)),
        "sharpe": float(g.mean() / g.std() * np.sqrt(ann)) if g.std() > 0 else np.nan,
        "t_nw": nw_t(g),
        "turnover": float(d.turnover.mean()),
        "gross_exposure": float(d.gross_exposure.mean()),
        "funding_ann": float(-d.funding.mean() * ann),
        "breakeven_bps": float(g.mean() / d.turnover.mean() * 1e4) if d.turnover.mean() > 0 else np.nan,
    }
    for c_bps in (5, 10):
        net = g - d.turnover.values * c_bps / 1e4 - d.funding.values
        out[f"sharpe_net{c_bps}"] = float(net.mean() / net.std() * np.sqrt(ann))
        out[f"mean_net{c_bps}_ann"] = float(net.mean() * ann)
    cum = np.cumsum(g)
    out["maxdd"] = float((np.maximum.accumulate(cum) - cum).max())
    return out


def main():
    spec = json.load(open(RES / "portfolio_spec.json"))
    syms, dates, base = load_base()
    isB = np.array([d >= SPLIT for d in dates])
    rows, series = [], {}
    # Price-based reference strategies, built the same way.
    refs = {"reversal_1d": (base["c_r1"], -1.0, 1), "momentum_20d": (base["c_r20"], 1.0, 20)}
    isB_rows = isB
    for name, (sig, s, h) in refs.items():
        series[name] = run(weights(sig, base, h, s), base)
    for name, (sig, sgn, h) in refs.items():
        series[f"hedged:{name}"] = run(weights(sig, base, h, sgn, hedged=True), base, hedged=True)
    for key, prefix, hedged in (("signals", "", False), ("signals_hedged", "hedged:", True)):
        comp = []
        for item in spec[key]:
            ds, col, sgn, h = item["dataset"], item["column"], float(item["sign"]), int(item["h"])
            z = pl.read_parquet(PANEL / f"{ds}.parquet", columns=["symbol", "date", col])
            sig = residualize(wide(z, col, syms, dates), base, isB_rows)
            comp.append(sgn * np.clip(sig, -1, 1))
            series[f"{prefix}{ds}:{col}:{h}"] = run(weights(sig, base, h, sgn, hedged), base, hedged)
        if comp:
            stack = np.stack(comp)
            n = np.isfinite(stack).sum(0)
            csig = np.where(n > 0, np.nansum(stack, 0) / np.maximum(n, 1), np.nan)
            hc = spec.get("composite_h_hedged" if hedged else "composite_h", 5)
            series[f"{prefix}composite"] = run(weights(csig, base, hc, 1.0, hedged), base, hedged)
    for name, df in series.items():
        df.index = dates
        for lab, m in (("full", np.ones(len(dates), bool)), ("A", ~isB), ("B", isB)):
            r = summary(df, m)
            r.update(strategy=name, period=lab)
            # Alpha against the two price-based strategies.
            if name.split("hedged:")[-1] not in refs:
                pre = "hedged:" if name.startswith("hedged:") else ""
                y = df.gross.values[m]
                X = np.column_stack([np.ones(m.sum()), series[f"{pre}reversal_1d"].gross.values[m],
                                     series[f"{pre}momentum_20d"].gross.values[m]])
                beta, *_ = np.linalg.lstsq(X, y, rcond=None)
                e = y - X @ beta
                # NW standard error of the intercept
                L = NW_LAGS
                XtX_inv = np.linalg.inv(X.T @ X)
                S = (X * e[:, None]).T @ (X * e[:, None])
                for l in range(1, L + 1):
                    G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None])
                    S += (1 - l / (L + 1)) * (G + G.T)
                V = XtX_inv @ S @ XtX_inv
                r.update(alpha_ann=float(beta[0] * 365), alpha_t=float(beta[0] / np.sqrt(V[0, 0])),
                         beta_rev=float(beta[1]), beta_mom=float(beta[2]))
            rows.append(r)
    pd.DataFrame(rows).to_csv(RES / "portfolios.csv", index=False, float_format="%.6g")
    allr = pd.concat({k: v for k, v in series.items()}, axis=1)
    allr.columns = [f"{a}|{b}" for a, b in allr.columns]
    allr.reset_index(names="date").to_parquet(DATA_DIR / "portfolio_returns.parquet")
    print(pd.DataFrame(rows)[["strategy", "period", "sharpe", "t_nw", "breakeven_bps",
                              "sharpe_net5", "alpha_t"]].to_string())


if __name__ == "__main__":
    main()
