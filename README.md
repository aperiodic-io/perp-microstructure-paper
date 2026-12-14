# Microstructure Signals and Crypto Perpetual Futures Returns from Five Minutes to Twenty Days

Daniel Szemerey and Mark Aron Szulyovszky (Aperiodic)

Working paper, December 2026, on SSRN: <https://ssrn.com/abstract=7780918>. The PDF is
[`paper/main.pdf`](paper/main.pdf). An interactive version of the daily grid is at
[aperiodic.io/research/microstructure-predictability](https://aperiodic.io/research/microstructure-predictability).
<!-- arXiv: add the link once posted. -->

> We test 195 measures of order flow, liquidity, and positioning as predictors of crypto perpetual
> futures returns on Binance from five minutes to twenty days, comparing each contract with its own
> history. Over five minutes, top-of-book imbalance predicts returns with a t-statistic of 21.4, and
> 178 of 975 tests survive a bootstrap correction for multiple testing, but the information is in
> the price within one bar and the predicted moves are smaller than the quoted spread. On daily bars
> no measure predicts volatility-scaled returns, though trade-run length and open interest predict
> returns net of Bitcoin.

This repository holds the code that downloads the data, runs every test, and writes every number,
table and figure in the paper, together with the results files it produced. The market data
themselves are not included.

## Layout

```
paper/      LaTeX source and the PDF; numbers.tex, tables/ and figures/ are written by the code
code/       the pipeline (Python 3.11+, polars, numpy, pandas, scipy, matplotlib, httpx)
results/    every estimate, as CSV and JSON: the input of every table and figure
```

## Reproducing the paper

The data come from the [Aperiodic API](https://aperiodic.io). Downloading the full history used
here needs an API key whose plan covers these datasets and dates; the free preview is not enough.

```bash
export APERIODIC_API_KEY=...          # your key
export PAPER_DATA_DIR=$PWD/data       # raw files and panels go here (about 30 GB)
cd code
python3 download.py --stage ohlcv                 # every crypto USDT perpetual, for the universe
python3 universe.py                               # daily top 100 by trailing 30-day dollar volume
python3 download.py --stage rest                  # the signal datasets around each contract's time in the universe
./run_all.sh                                      # daily panel, tests, bootstrap, portfolios, tables, PDF
PAPER_ZWIN=20 python3 panel.py && PAPER_ZWIN=20 python3 tests.py      # signal-window robustness
PAPER_ZWIN=120 python3 panel.py && PAPER_ZWIN=120 python3 tests.py
python3 calibrate.py                              # size of the t-test under the null
python3 intraday.py windows                       # who is in each intraday sample, and when
python3 download.py --interval 1h --stage windows --http2
python3 download.py --interval 5m --stage windows --http2
python3 intraday.py panel 1h 3 && python3 intraday.py panel 5m 3
python3 tests_intraday.py 1h 3 && python3 tests_intraday.py 5m 3   # about an hour each on four cores
python3 mtest.py 1h && python3 mtest.py 5m
python3 intraday.py panel 1h30 4 && python3 intraday.py panel 1d30 4      # the same-sample checks
python3 tests_intraday.py 1h30 3 && python3 tests_intraday.py 1d30 3
python3 mtest.py 1h30 && python3 mtest.py 1d30
python3 robust_intraday.py 5m && python3 robust_intraday.py 1h && python3 robust_daily.py
python3 tables.py && python3 figures.py && (cd ../paper && latexmk -pdf main.tex)
```

Without a key you can still trace every number: `paper/numbers.tex`, `paper/tables/` and
`paper/figures/` are committed, and each comes from a file in `results/` through `tables.py`,
`intraday_tables.py`, `robust_tables.py` or `figures.py`. Rebuilding them needs the downloaded
data, since a few inputs (quoted spreads, portfolio returns) are computed from market data that
this repository does not include.

## The pipeline

| Script | Does |
|---|---|
| `download.py` | Bars from the API, one parquet per dataset and contract |
| `universe.py` | The daily universe, ranked at each close with information known then |
| `panel.py` | Trailing 60-day z-scores, forward returns and targets, controls, price elasticities |
| `describe.py` | Table I, Figure 2, and the quoted half-spreads |
| `tests.py` | Pooled fixed-effects regressions with Driscoll-Kraay t-statistics on daily bars |
| `intraday.py` | Five-minute and hourly samples (and the same-sample checks), signals, targets, controls |
| `tests_intraday.py` | Intraday regressions: contract and bar-of-day fixed effects, standard errors from daily sums |
| `mtest.py` | Holm, Benjamini-Hochberg, Benjamini-Yekutieli, stationary-bootstrap max-t, Romano-Wolf step-down |
| `robust_intraday.py`, `robust_daily.py` | Mid-price and delayed returns; funding, control ablation, basis checks |
| `select_signals.py`, `portfolios.py` | Signals chosen on the first half only; time-series portfolios, costs, funding |
| `calibrate.py` | Simulated null signals: does the t-test reject 5% of the time? |
| `tables.py`, `results_tables.py`, `intraday_tables.py`, `robust_tables.py`, `figures.py` | Every number, table and figure |
| `make_arxiv.sh` | The arXiv source bundle |

## Citation

```bibtex
@techreport{szemerey2026microstructure,
  title  = {Microstructure Signals and Crypto Perpetual Futures Returns from Five Minutes to Twenty Days},
  author = {Szemerey, Daniel and Szulyovszky, Mark Aron},
  year   = {2026},
  type   = {Working paper},
  institution = {Aperiodic},
  url    = {https://ssrn.com/abstract=7780918}
}
```

## Licence and disclosure

The code is released under the MIT licence (`LICENSE`). The results files are derived statistics
and may be reused with credit. The market data are not included and are available under
Aperiodic's terms. Both authors co-founded Aperiodic, which sells the data; the paper's title-page
footnote says so, and describes how generative AI was used in preparing the work.
