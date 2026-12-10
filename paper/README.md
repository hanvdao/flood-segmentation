# Paper: Multimodal Flood Segmentation under Geographic and Input Shift

LaTeX source of the CS399 paper. pdfLaTeX + BibTeX, standard packages only, so it builds on Overleaf
(free plan) and locally.

```
main.tex              preamble, title, section order
sections/*.tex        one file per section (abstract ... appendix)
tables/*.tex          generated tables: do not edit by hand
figures/              figures copied (and downsized) from docs/results_full
refs.bib              references (checked against publisher/arXiv pages, Dec 2026)
scripts/event_level.py  event-macro IoU, hierarchical bootstrap, Holm tests, chip-failure sensitivity
                        (writes docs/results_full/event_level/)
scripts/model_size.py   analytic parameter and MAC counts
scripts/ablation_level.py  ablation contrasts and cloud-severity table (docs/results_abl/summary/)
scripts/conformal_resplit.py  conformal coverage from histograms under other calibration splits
scripts/apply_pixel_rerun.py  copies the pixel-metric re-evaluation (docs/results_pix) into docs/results_full
scripts/significance.py  p-values with 10,000 resamples, Vietnam per-event sign-flip tests, seed pairs,
                        results without EMSR848, other chip-level failure scores
scripts/make_teaser.py   Figure 1 (figures/teaser_vietnam.png)
scripts/make_tables.py  regenerates tables/*.tex from docs/results_full/*.csv
```

## Build

* **Overleaf:** New Project → Upload Project → `cs399_paper_overleaf.zip` (or a zip of this folder).
  The main document is `main.tex`; compiler pdfLaTeX (the default).
* **VS Code:** install a TeX distribution (MacTeX on macOS) and the *LaTeX Workshop* extension, open this
  folder, and save `main.tex` to build (it runs latexmk). From a terminal: `latexmk -pdf main.tex`.
* **Tables:** after changing results, run from the repository root `python paper/scripts/event_level.py`,
  `python paper/scripts/ablation_level.py`, `python paper/scripts/make_tables.py`,
  `python paper/scripts/significance.py` and `python paper/scripts/make_tables.py` again (the last pass
  uses the 10,000-resample p-values for bold type).

`\todo{...}` notes print in red; set `\notodostrue` in `main.tex` to hide them.

## Still to do by hand

* Institution, advisor and acknowledgements (marked `\todo`).
* Venue of Hertel et al. (2023) (listed as a preprint).
* Related work: the TGIS Hanoi flood paper (doi:10.1111/tgis.70342) could not be opened and is a `\todo`.
* GEOID-Flood v1.1 commit hash (only the revision tag is recorded).
