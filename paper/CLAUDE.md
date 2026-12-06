# Notes for Claude Code when editing this paper

- Every number in the text must come from `docs/results_full` (CSV files) or `tables/*.tex`. Never invent or
  round differently from the tables; if a number changes, rerun `python paper/scripts/make_tables.py`
  from the repository root and update the prose that quotes it.
- Do not edit `tables/*.tex` by hand; change `scripts/make_tables.py` instead.
- Keep it compiling with pdfLaTeX + BibTeX on Overleaf: no shell-escape, no minted, no biber.
- Significance claims follow `docs/results_full/event_level/fusion_gain_holm.csv`: call a difference
  significant only when its Holm-adjusted p is below 0.05; say separately whether the hierarchical
  (activation then tile) interval also excludes zero.
- The paper is an empirical audit: report pooled and event-macro IoU, call conformal results
  "empirical marginal coverage", and call the threshold baseline "Otsu-inspired".
- Build check: `cd paper && latexmk -pdf -interaction=nonstopmode main.tex`.
