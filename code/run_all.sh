#!/usr/bin/env bash
# Rebuild the paper from the raw downloads: universe, panel, tests, multiple testing,
# portfolios, tables, figures, PDF. Downloads are separate (download.py), since they take hours.
set -euo pipefail
cd "$(dirname "$0")"
export PAPER_DATA_DIR="${PAPER_DATA_DIR:-$(cd .. && pwd)/data}"
python3 universe.py
python3 panel.py
python3 describe.py
python3 tests.py
python3 mtest.py
python3 select_signals.py
python3 portfolios.py
python3 tables.py
python3 figures.py
cd ../paper
latexmk -pdf -interaction=nonstopmode -quiet main.tex
