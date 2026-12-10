# Full-data rerun results (Dec 2026)

Kaggle notebook versions: V6 = training (9 runs, scriptVersionId 377120281), V7 = full_eval (377355904).
Training data: all GEOID-Flood train/val tiles except Vietnam, 2 random 256 px chips per tile
(train 7,191 tiles, val 1,006 tiles, cut in two CPU sessions). 3 seeds x {s1_only, early_all, mid_all}, ResNet-18, 25 x 400 steps.
Evaluation: 1,000 event-balanced chips per domain (geoid_test_id, geoid_heldout_2026, vietnam_geoid);
95% CIs from 2,000 tile-cluster bootstrap resamples. Baseline: Otsu thresholding of S1 VV (global val-fitted and per-chip).

| folder | contents |
|---|---|
| summary/ | main_iou, fusion_gain, vietnam_events, chip_uncertainty, uncertainty CSVs + fig_*.png (scripts/summarize_results.py) |
| figures/ | dataset samples, qualitative predictions with the Otsu column, shift examples, training curves (scripts/make_figures.py) |
| dataset/ | dataset_summary, events, countries (scripts/dataset_stats.py) |
| mid_all/, early_all/, s1_only/, otsu/ | per-model results.csv (per seed/method/shift), chips.csv.gz (per-chip counts), calibration.json (temperatures, conformal q, Otsu threshold) |
| training/ | per-run config.yaml and metrics.csv (training curves) |
| logs/ | evaluation job logs |

Caveat for dataset/dataset_summary.csv: the evaluation session could attach only half of the cut chips
(Kaggle allows one dataset per notebook), so its train/val rows (7,187 / 1,038 chips) describe that half.
Training itself used all chips: about 14,370 train chips from 7,191 tiles and about 2,010 val chips from 1,006 tiles.
EMSR399 in vietnam_events.csv has only 4 tiles, so its interval is not reliable.

## Pixel-metric rerun (Dec 10)

The first evaluation drew its pixel sample (ECE, NLL, AUROC, AURC, selective IoU, conformal coverage) only
from the first 800 of 1,000 chips per domain. `docs/results_pix/<model>/results.csv` is a re-evaluation of
the three main models on clean and s2_clouds inputs with the fixed sampler (Kaggle floodseg-ablations V6,
MODE pix_eval). `paper/scripts/apply_pixel_rerun.py` copies those pixel columns into
`<model>/results.csv` (original kept as `results_v7.csv`); IoU columns are unchanged. Pixel metrics of
the other shifts still come from the first evaluation and are not used in the paper.
