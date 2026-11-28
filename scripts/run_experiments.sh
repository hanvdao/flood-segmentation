#!/usr/bin/env bash
# All training runs of the study. Each line resumes if interrupted; run them in any order.
# GPU time per run depends on the machine; check secs/epoch in runs/*/metrics.csv after epoch 0.
set -euo pipefail
CFG=configs/geoid_fusion.yaml
T="python -m floodseg.train --config $CFG"
case "${1:-core}" in
  core)   # RQ1: does fusion help, and which kind?
    $T --set run_name=s1_only model.fusion=early "model.modalities=[s1_post,s1_pre]"
    $T --set run_name=s1_dem  model.fusion=early "model.modalities=[s1_post,s1_pre,dem]"
    $T --set run_name=early_all model.fusion=early
    $T --set run_name=mid_all   model.fusion=mid
    $T --set run_name=late_all  model.fusion=late
    ;;
  ensemble)  # RQ2: uncertainty; 4 more seeds of the best fusion model (edit run_name/fusion to match)
    for s in 1 2 3 4; do $T --seed $s --set run_name=mid_all model.fusion=mid; done
    for s in 1 2 3 4; do $T --seed $s --set run_name=s1_only model.fusion=early "model.modalities=[s1_post,s1_pre]"; done
    ;;
  ablation)  # RQ3: robustness to missing modalities
    $T --set run_name=mid_all_nodrop model.fusion=mid train.modality_dropout=0
    $T --set run_name=early_all_nodrop model.fusion=early train.modality_dropout=0
    ;;
  eval)
    for r in s1_only mid_all; do
      python -m floodseg.evaluate --config $CFG --ckpt runs/${r}_seed{0,1,2,3,4}/best.pt --out results/$r
    done
    for r in s1_dem early_all late_all mid_all_nodrop early_all_nodrop; do
      python -m floodseg.evaluate --config $CFG --ckpt runs/${r}_seed0/best.pt --methods single temp mcd --out results/$r
    done
    ;;
esac
