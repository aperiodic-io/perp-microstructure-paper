"""Size of the Driscoll-Kraay test under the null (footnote in Section II.B).

Each replication draws, for every contract, an AR(1) signal independent of returns, with the
median persistence of the real signals, standardized and clipped like them, on the actual
universe days and actual returns. The share of replications with |t| > 1.96 is the test's size;
it should be close to 5% if the standard errors are right.
Writes results/calibration.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.signal import lfilter

from tests import END, HORIZONS, START, fe_dk, lags

DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
RES = Path(__file__).resolve().parent.parent / "results"
REPS = 500
SEED = 7


def main():
    grid = pd.read_csv(RES / "grid.csv")
    rho = float(grid.drop_duplicates(["dataset", "column"]).rho1.median())
    tg = pl.read_parquet(DATA_DIR / "panel" / "targets.parquet").filter(
        pl.col("in_univ") & (pl.col("date") >= START) & (pl.col("date") <= END)).sort("symbol", "date")
    dates = tg["date"].unique().sort().to_list()
    di = {d: i for i, d in enumerate(dates)}
    T = len(dates)
    sid = tg["symbol"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    did = np.array([di[d] for d in tg["date"].to_list()])
    rng = np.random.default_rng(SEED)
    ns = sid.max() + 1
    out = {"rho": rho, "reps": REPS}
    # Two designs: signals independent across contracts, and signals with a common component
    # that carries half of their variance (as market-wide flow would).
    for common in (0.0, 0.5):
        for h in (1, 5, 20):
            y = tg[f"vs_{h}"].to_numpy().astype(float)
            ok = np.isfinite(y)
            _, s2 = np.unique(sid[ok], return_inverse=True)
            ts = []
            for _ in range(REPS):
                e = (np.sqrt(1 - common) * rng.standard_normal((ns, T)) +
                     np.sqrt(common) * rng.standard_normal((1, T)))
                x = lfilter([1.0], [1.0, -rho], e, axis=1) * np.sqrt(1 - rho ** 2)
                z = np.clip(x[sid, did], -3, 3)
                b, t, *_ = fe_dk(z[ok], y[ok], s2, did[ok], T, lags(h))
                ts.append(t)
            ts = np.array(ts)
            out[f"c{common}_h{h}"] = {"size_5pct": float((np.abs(ts) > 1.96).mean()),
                                      "size_1pct": float((np.abs(ts) > 2.58).mean()), "sd_t": float(ts.std())}
            print(common, h, out[f"c{common}_h{h}"], flush=True)
    json.dump(out, open(RES / "calibration.json", "w"), indent=1)


if __name__ == "__main__":
    main()
