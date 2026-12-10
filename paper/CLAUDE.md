# Notes for Claude Code when editing this paper

- Every number in the text must come from `docs/results_full` (CSV files) or `tables/*.tex`. Never invent or
  round differently from the tables; if a number changes, rerun `python paper/scripts/make_tables.py`
  from the repository root and update the prose that quotes it.
- Do not edit `tables/*.tex` by hand; change `scripts/make_tables.py` instead.
- Bold type in tables uses the 10,000-resample Holm p-values in `docs/results_full/event_level/pvalues_b10k.csv`
  (from `paper/scripts/significance.py`). Vietnamese contrasts: also cite the per-event signs and sign-flip p
  (`vn_event_contrasts.csv`), which cannot go below 0.0625 with five events.
- Keep it compiling with pdfLaTeX + BibTeX on Overleaf: no shell-escape, no minted, no biber.
- Significance claims follow `p_holm_b10k` in `docs/results_full/event_level/pvalues_b10k.csv`: call a difference
  significant only when its Holm-adjusted p is below 0.05; say separately whether the hierarchical
  (activation then tile) interval also excludes zero.
- The paper is an empirical audit: report pooled and event-macro IoU, call conformal results
  "empirical marginal coverage", and call the threshold baseline "Otsu-inspired".
- Build check: `cd paper && latexmk -pdf -interaction=nonstopmode main.tex`.
- Han's choices (Dec 10): no GitHub link or code-availability section, no Kaggle/compute mentions in the text,
  no Baseline/Compute/Reference-label/Remaining-ablation limitation bullets, no TGIS Hanoi citation, no AI
  acknowledgement (written elsewhere). Acknowledgements list the literature the self-directed study drew on.
