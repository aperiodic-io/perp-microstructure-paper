"""Multiple-testing corrections for the family of column-horizon tests (Section IV.B).

Family: every non-price column x every horizon, volatility-scaled target, full sample.

  * Counts of |t| above 1.96, 2.58 and 3.0 (Harvey, Liu and Zhu, 2016), against the count a
    family of independent null tests would give.
  * Holm (1979) and Bonferroni: family-wise error rate.
  * Benjamini and Hochberg (1995), and Benjamini and Yekutieli (2001) for arbitrary dependence:
    false discovery rate.
  * Effective number of independent signals from the eigenvalues of their correlation matrix
    (Li and Ji, 2005), and the Bonferroni bound that uses it.
  * The bootstrap distribution of the largest |t| in the family under the null, with the
    Romano and Wolf (2005) step-down procedure: stationary bootstrap of days (Politis and
    Romano, 1994), so the dependence across signals, contracts and horizons is kept.

Writes results/mtest.json and adds the decision columns to results/grid_mt.csv.
"""
from __future__ import annotations

import json
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

from tests import lrv
from scipy import stats

DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
RES = Path(__file__).resolve().parent.parent / "results"
B = 1000
BLOCK = 20
SEED = 20261202
ALPHA = 0.05


def holm(p, alpha=ALPHA):
    order = np.argsort(p)
    m = len(p)
    rej = np.zeros(m, bool)
    for k, i in enumerate(order):
        if p[i] <= alpha / (m - k):
            rej[i] = True
        else:
            break
    return rej


def bh(p, alpha=ALPHA, dependent=False):
    m = len(p)
    c = np.sum(1.0 / np.arange(1, m + 1)) if dependent else 1.0
    order = np.argsort(p)
    thresh = alpha * np.arange(1, m + 1) / (m * c)
    below = p[order] <= thresh
    rej = np.zeros(m, bool)
    if below.any():
        k = np.max(np.nonzero(below)[0])
        rej[order[: k + 1]] = True
    return rej


def m_eff(corr: np.ndarray) -> float:
    ev = np.abs(np.linalg.eigvalsh(corr))
    return float(np.sum((ev >= 1).astype(float) + (ev - np.floor(ev))))


def stationary_indices(T, block, rng):
    idx = np.empty(T, dtype=np.int64)
    i = rng.integers(T)
    p = 1.0 / block
    for t in range(T):
        idx[t] = i
        i = rng.integers(T) if rng.random() < p else (i + 1) % T
    return idx


def family(fam: pd.DataFrame, G: np.ndarray, keys: pd.DataFrame, tcol: str, me_h: float, tag: str):
    """Apply every correction to one family of tests. fam rows align with G rows and keys."""
    assert len(fam) == len(keys) == G.shape[0], (len(fam), len(keys), G.shape)
    assert (fam[["dataset", "column", "h"]].values == keys[["dataset", "column", "h"]].values).all()
    t = fam[tcol].values.astype(float)
    p = 2 * stats.norm.sf(np.abs(t))
    K, T = G.shape
    se = np.sqrt(keys.var_b.values)
    # Stationary bootstrap of days; scores centred at their means, studentised with the
    # full-sample standard error.
    rng = np.random.default_rng(SEED)
    Gc = G - G.mean(axis=1, keepdims=True)
    tstar_abs = np.empty((B, K), dtype=np.float32)
    for r in range(B):
        idx = stationary_indices(T, BLOCK, rng)
        tstar_abs[r] = np.abs(Gc[:, idx].sum(axis=1) / se)
    crit = float(np.quantile(np.nanmax(tstar_abs, axis=1), 1 - ALPHA))
    # Global test on the number of rejections (in the spirit of Fama and French, 2010): how many
    # |t| > 1.96 does a null family with the same dependence produce?
    n196_star = (tstar_abs > 1.96).sum(axis=1)
    n3_star = (tstar_abs > 3.0).sum(axis=1)
    # Romano-Wolf step-down.
    absT = np.abs(t)
    rej = np.zeros(K, bool)
    c = crit
    while True:
        cand = np.isfinite(absT) & ~rej
        if not cand.any():
            break
        c = float(np.quantile(np.nanmax(np.where(cand, tstar_abs, 0), axis=1), 1 - ALPHA))
        new = cand & (absT > c)
        if not new.any():
            break
        rej |= new
    d = {"p": p, "holm": holm(p), "bh": bh(p), "by": bh(p, dependent=True), "hlz3": absT > 3.0,
         "boot_max": absT > crit, "rw": rej, "bonf_meff": p < ALPHA / me_h}
    for k, v in d.items():
        fam[f"{k}_{tag}" if tag else k] = v
    out = {
        "K": int(K), "T": int(T), "B": B, "block": BLOCK,
        "n_abs_t_gt_196": int((absT > 1.96).sum()), "expected_196": float(0.05 * K),
        "n_abs_t_gt_258": int((absT > 2.58).sum()), "expected_258": float(0.01 * K),
        "n_abs_t_gt_3": int((absT > 3).sum()), "expected_3": float(2 * stats.norm.sf(3) * K),
        "holm": int(d["holm"].sum()), "bh": int(d["bh"].sum()), "by": int(d["by"].sum()),
        "hlz3": int(d["hlz3"].sum()), "boot_max_crit": crit, "boot_max": int(d["boot_max"].sum()),
        "max_abs_t": float(np.nanmax(absT)),
        "count196_null_p50": float(np.median(n196_star)), "count196_null_p95": float(np.quantile(n196_star, 0.95)),
        "count196_pvalue": float((n196_star >= (absT > 1.96).sum()).mean()),
        "count3_null_p95": float(np.quantile(n3_star, 0.95)),
        "count3_pvalue": float((n3_star >= (absT > 3.0).sum()).mean()),
        "rw": int(rej.sum()), "rw_last_crit": c, "bonf_meff": int(d["bonf_meff"].sum()),
        "bonf_meff_t": float(stats.norm.isf(ALPHA / 2 / me_h)), "bonf_t": float(stats.norm.isf(ALPHA / 2 / K)),
        "by_horizon": {int(h): {"K": int(len(g)), "n196": int((np.abs(g[tcol]) > 1.96).sum()),
                                "n3": int((np.abs(g[tcol]) > 3).sum()),
                                "holm": int(d["holm"][g.index].sum()), "bh": int(d["bh"][g.index].sum()),
                                "by": int(d["by"][g.index].sum()), "rw": int(rej[g.index].sum()),
                                # The same count in the null bootstrap samples, for this horizon alone.
                                "n196_null_p50": float(np.median((tstar_abs[:, g.index] > 1.96).sum(axis=1))),
                                "n196_null_p95": float(np.quantile((tstar_abs[:, g.index] > 1.96).sum(axis=1), 0.95))}
                       for h, g in fam.groupby("h")},
    }
    # Calibration: under the null each bootstrap t-statistic should have a standard deviation near
    # one. Scores that stay correlated beyond the lags of the standard errors push it above one; the
    # step-down procedure uses the bootstrap distribution and so accounts for them, but |t| > 1.96
    # counts do not. As a check, the same t-statistics with 40 lags of days.
    rms = np.sqrt(np.mean(tstar_abs.astype(np.float64) ** 2, axis=0))
    out["tstar_sd_median"] = float(np.median(rms))
    out["tstar_sd_p90"] = float(np.quantile(rms, 0.9))
    out["tstar_sd_max"] = float(rms.max())
    if "b" in fam:
        bcol = "b" if tcol == "t" else "b_ctrl"
        se40 = np.sqrt(np.array([lrv(g, 40) for g in G]))
        t40 = fam[bcol].values / se40
        out["n196_L40"] = int((np.abs(t40) > 1.96).sum())
        out["max_abs_t_L40"] = float(np.nanmax(np.abs(t40)))
    # How often, under the null, does at least one horizon's count exceed its own 95th percentile?
    # The benchmark for reading one horizon's excess when every horizon is looked at.
    cs = np.column_stack([(tstar_abs[:, g.index] > 1.96).sum(axis=1) for _, g in fam.groupby("h")])
    q95 = np.quantile(cs, 0.95, axis=0)
    out["any_horizon_above_p95"] = float((cs > q95).any(axis=1).mean())
    # How many horizons are above their own 95th percentile, and how often the null gives as many.
    obs = np.array([(np.abs(g[tcol]) > 1.96).sum() for _, g in fam.groupby("h")])
    k = int((obs > q95).sum())
    out["horizons_above_p95"] = k
    out["horizons_above_p95_pvalue"] = float(((cs > q95).sum(axis=1) >= k).mean()) if k else 1.0
    return out


def run_target(grid: pd.DataFrame, tgt: str, me_h: float, iv: str = ""):
    """iv '' is the daily family; '1h' and '5m' read the intraday scores, summed by day."""
    pre = f"{iv}_" if iv else ""
    fam = grid[grid.target == tgt].reset_index(drop=True)
    G = np.load(DATA_DIR / f"G_{pre}{tgt}.npy")
    keys = pd.read_csv(DATA_DIR / f"G_{pre}{tgt}_keys.csv")
    raw = family(fam, G, keys, "t", me_h, "")
    # Controlled family: tests with a controlled estimate, without the own-return columns.
    GC = np.load(DATA_DIR / f"G_ctrl_{pre}{tgt}.npy")
    kc = pd.read_csv(DATA_DIR / f"G_ctrl_{pre}{tgt}_keys.csv")
    mrg = fam.reset_index().merge(kc.reset_index(), on=["dataset", "column", "h"], suffixes=("", "_k"))
    keep = ~mrg.own_return.astype(bool).values
    sub = fam.loc[mrg["index"].values[keep]].reset_index()
    ctrl = family(sub, GC[mrg["index_k"].values[keep]],
                  kc.loc[mrg["index_k"].values[keep]].reset_index(drop=True), "t_ctrl", me_h, "c")
    for col in [c for c in sub.columns if c.endswith("_c")]:
        fam.loc[sub["index"].values, col] = sub[col].values
    return fam, raw, ctrl


def intraday_corr(iv: str, n_files: int = 60, n_rows: int = 400_000) -> pd.DataFrame:
    """Correlation of the z-scores on the bars of an intraday sample, from a sample of contracts."""
    import polars as pl
    files = sorted((DATA_DIR / f"panel_{iv}").glob("*.parquet"))
    rng = np.random.default_rng(SEED)
    pick = [files[i] for i in sorted(rng.choice(len(files), min(n_files, len(files)), replace=False))]
    frames = [pl.read_parquet(f, columns=[c for c in pl.read_parquet_schema(f) if ":" in c]) for f in pick]
    df = pl.concat(frames, how="diagonal_relaxed").to_pandas()
    if len(df) > n_rows:
        df = df.sample(n_rows, random_state=SEED)
    return df.corr(min_periods=5000)


def main_intraday(iv: str):
    out = RES / iv
    grid = pd.read_csv(out / "grid.csv")
    corr = intraday_corr(iv)                             # the signals' correlation on these bars
    cm = np.nan_to_num(corr.values, nan=0.0)
    np.fill_diagonal(cm, 1.0)
    me = m_eff(cm)
    me_h = me * grid.h.nunique()
    res = {"m_eff_columns": me, "m_eff_tests": me_h}
    for tgt, tag in (("vs", ""), ("dir", "dir_"), ("res", "res_")):
        fam, res[f"{tag}raw"], res[f"{tag}ctrl"] = run_target(grid, tgt, me_h, iv)
        fam.to_csv(out / f"grid_mt{'' if tgt == 'vs' else '_' + tgt}.csv", index=False, float_format="%.6g")
    json.dump(res, open(out / "mtest.json", "w"), indent=1)
    for k in ("raw", "ctrl", "dir_raw", "dir_ctrl", "res_raw", "res_ctrl"):
        print(iv, k, {a: b for a, b in res[k].items() if a != "by_horizon"})


def main():
    if len(sys.argv) > 1:
        return main_intraday(sys.argv[1])
    grid = pd.read_csv(RES / "grid.csv")
    corr = pd.read_csv(RES / "corr.csv", index_col=0)
    # Pairs observed together on fewer than 5,000 contract-days have no estimate; treating them
    # as uncorrelated raises the effective number of tests, which is the conservative choice.
    cm = np.nan_to_num(corr.values, nan=0.0)
    np.fill_diagonal(cm, 1.0)
    me = m_eff(cm)
    me_h = me * grid.h.nunique()
    res = {"m_eff_columns": me, "n_columns_corr": int(len(cm)), "m_eff_tests": me_h}
    fam, res["raw"], res["ctrl"] = run_target(grid, "vs", me_h)
    fam.to_csv(RES / "grid_mt.csv", index=False, float_format="%.6g")
    famd, res["dir_raw"], res["dir_ctrl"] = run_target(grid, "dir", me_h)
    famd.to_csv(RES / "grid_mt_dir.csv", index=False, float_format="%.6g")
    famr, res["res_raw"], res["res_ctrl"] = run_target(grid, "res", me_h)
    famr.to_csv(RES / "grid_mt_res.csv", index=False, float_format="%.6g")
    json.dump(res, open(RES / "mtest.json", "w"), indent=1)
    for k in ("raw", "ctrl", "dir_raw", "dir_ctrl", "res_raw", "res_ctrl"):
        print(k, {a: b for a, b in res[k].items() if a != "by_horizon"})


if __name__ == "__main__":
    main()
