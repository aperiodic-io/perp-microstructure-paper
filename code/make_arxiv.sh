#!/bin/bash
# Build the arXiv source bundle: the LaTeX sources, the generated tables and numbers, the style
# file and the figure PDFs, and nothing else (no .aux, .log or .pdf, which arXiv asks authors not
# to upload). The bibliography is a thebibliography environment in references.tex, so no .bbl is
# needed. The bundle is compiled once in a clean directory to check that it builds on its own.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$HERE/submission/arxiv-source.tar.gz}"
STAGE="$(mktemp -d)"
cd "$HERE/paper"
cp main.tex jfstyle.sty meta.tex numbers.tex abstract.tex intro_findings.tex concl_text.tex \
   references.tex floats.tex sec_*.tex "$STAGE/"
mkdir -p "$STAGE/tables" "$STAGE/figures"
cp tables/*.tex "$STAGE/tables/"
cp figures/*.pdf "$STAGE/figures/"
( cd "$STAGE" && for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null; done
  grep -E "Undefined|undefined" main.log && { echo "undefined references in the bundle"; exit 1; } || true
  rm -f main.aux main.log main.out main.pdf )
tar -czf "$OUT" -C "$STAGE" .
rm -rf "$STAGE"
echo "$OUT"
