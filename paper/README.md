# Paper: Multimodal Flood Segmentation under Geographic and Input Shift

LaTeX source of the CS399 paper. pdfLaTeX + BibTeX, standard packages only, so it builds on Overleaf
(free plan) and locally.

```
main.tex              preamble, title, section order
sections/*.tex        one file per section (abstract ... appendix)
tables/*.tex          generated tables: do not edit by hand
figures/              figures copied (and downsized) from docs/results_full
refs.bib              references (entries marked "% verify" still need checking)
scripts/event_level.py  event-macro IoU, hierarchical bootstrap, Holm tests, chip-failure sensitivity
                        (writes docs/results_full/event_level/)
scripts/model_size.py   analytic parameter and MAC counts
scripts/make_tables.py  regenerates tables/*.tex from docs/results_full/*.csv
```

## Build

* **Overleaf:** New Project → Upload Project → `cs399_paper_overleaf.zip` (or a zip of this folder).
  The main document is `main.tex`; compiler pdfLaTeX (the default).
* **VS Code:** install a TeX distribution (MacTeX on macOS) and the *LaTeX Workshop* extension, open this
  folder, and save `main.tex` to build (it runs latexmk). From a terminal: `latexmk -pdf main.tex`.
* **Tables:** after changing results, run `python paper/scripts/event_level.py` and then
  `python paper/scripts/make_tables.py` from the repository root.

`\todo{...}` notes print in red; set `\notodostrue` in `main.tex` to hide them.

## Still to do by hand

* Institution, advisor and acknowledgements (marked `\todo`).
* Check the references marked `% verify` in `refs.bib` and the venue of Hertel et al. (2023).
* Related work: the TGIS Hanoi flood paper (doi:10.1111/tgis.70342) could not be opened and is a `\todo`.
* GEOID-Flood v1.1 commit hash (only the revision tag is recorded).
