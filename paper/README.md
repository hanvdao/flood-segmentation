# Paper: Robust Multimodal Machine Learning for Flood Segmentation in Vietnam

LaTeX source of the CS399 paper. pdfLaTeX + BibTeX, standard packages only, so it builds on Overleaf
(free plan) and locally.

```
main.tex              preamble, title, section order
sections/*.tex        one file per section (abstract ... appendix)
tables/*.tex          generated tables: do not edit by hand
figures/              figures copied (and downsized) from docs/results_full
refs.bib              references (entries marked "% verify" still need checking)
scripts/make_tables.py  regenerates tables/*.tex from docs/results_full/*.csv
```

## Build

* **Overleaf:** New Project → Upload Project → `cs399_paper_overleaf.zip` (or a zip of this folder).
  The main document is `main.tex`; compiler pdfLaTeX (the default).
* **VS Code:** install a TeX distribution (MacTeX on macOS) and the *LaTeX Workshop* extension, open this
  folder, and save `main.tex` to build (it runs latexmk). From a terminal: `latexmk -pdf main.tex`.
* **Tables:** after changing results, run `python paper/scripts/make_tables.py` from the repository root.

`\todo{...}` notes print in red; set `\notodostrue` in `main.tex` to hide them.

## Still to do by hand

* Institution, advisor and acknowledgements (marked `\todo`).
* Check the references marked `% verify` in `refs.bib` and the venue of Hertel et al. (2023).
