#!/usr/bin/env bash
# All training runs of the study. Each line resumes if interrupted; run them in any order.
# GPU time per run depends on the machine; check secs/epoch in runs/*/metrics.csv after epoch 0.
set -euo pipefail
CFG=configs/geoid_fusion.yaml
T="python -m floodseg.train --config $CFG"
# Budget plan (< $20 of GPU): ./scripts/run_experiments.sh budget  then  budget_eval
# ResNet-18, data subset from scripts/make_subset.py, 3 models, 3 seeds of the fusion model.
B="model.encoder=resnet18 train.epochs=25 train.max_steps_per_epoch=400 train.max_val_batches=60 ${EXTRA:-}"
case "${1:-core}" in
  budget)
    $T --set run_name=s1_only   model.fusion=early "model.modalities=[s1_post,s1_pre]" $B
    $T --set run_name=early_all model.fusion=early $B
    for s in 0 1 2; do $T --seed $s --set run_name=mid_all model.fusion=mid $B; done
    ;;
  budget_eval)   # EVAL_ARGS e.g. "--max-chips 1000 --num-workers 4"
    E="python -m floodseg.evaluate --config $CFG ${EVAL_ARGS:-}"
    $E --ckpt runs/mid_all_seed{0,1,2}/best.pt --out results/mid_all
    for r in s1_only early_all; do
      $E --ckpt runs/${r}_seed0/best.pt --methods single temp mcd --out results/$r
    done
    ;;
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
