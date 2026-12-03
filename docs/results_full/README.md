# Full-data rerun results (Dec 2026)

Kaggle notebook versions: V6 = training (9 runs, scriptVersionId 377120281), V7 = full_eval (377355904).
Train on all GEOID-Flood train tiles except Vietnam (2 chips/tile), 3 seeds x {s1_only, early_all, mid_all}, ResNet-18.
Eval: 1,000 event-balanced chips per domain (geoid_test_id, geoid_heldout_2026, vietnam_geoid), 95% CIs from 2,000 tile-cluster bootstrap resamples.

Files copied from the summary printed in the V7 log (scripts/summarize_results.py):
- vietnam_events.csv: flood IoU per Vietnam CEMS activation (EMSR399 has only 4 tiles, so its CI is unreliable)
- fusion_gain.csv: paired flood-IoU differences between models, per domain and shift
- chip_uncertainty.csv: chip entropy vs chip error (Spearman) and AUROC of entropy for failed chips

Still to add from the Kaggle output: main_iou.csv, uncertainty.csv, figures, dataset statistics.
