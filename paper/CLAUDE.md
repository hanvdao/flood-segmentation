# Notes for Claude Code when editing this paper

- Every number in the text must come from `docs/results_full` (CSV files) or `tables/*.tex`. Never invent or
  round differently from the tables; if a number changes, rerun `python paper/scripts/make_tables.py`
  from the repository root and update the prose that quotes it.
- Do not edit `tables/*.tex` by hand; change `scripts/make_tables.py` instead.
- Keep it compiling with pdfLaTeX + BibTeX on Overleaf: no shell-escape, no minted, no biber.
- Significance claims follow the paired tile-bootstrap intervals in `docs/results_full/summary/fusion_gain.csv`:
  call a difference significant only when its 95% interval excludes zero.
- Build check: `cd paper && latexmk -pdf -interaction=nonstopmode main.tex`.
