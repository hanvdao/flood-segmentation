#!/usr/bin/env bash
# All training runs of the study. Each line resumes if interrupted; run them in any order.
# GPU time per run depends on the machine; check secs/epoch in runs/*/metrics.csv after epoch 0.
set -euo pipefail
CFG=configs/geoid_fusion.yaml
T="python -m floodseg.train --config $CFG"
# Budget plan (< $20 of GPU): ./scripts/run_experiments.sh budget  then  budget_eval
# ResNet-18, data subset from scripts/make_subset.py, 3 models, 3 seeds of the fusion model.
B="model.encoder=resnet18 train.epochs=25 train.max_steps_per_epoch=400 train.max_val_batches=60 ${EXTRA:-}"
# Kaggle sessions stop at 12 h and then lose their output: ablation jobs stop at MAX_HOURS (default 11) and resume next session
export MAX_HOURS=${MAX_HOURS:-11}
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
  full)   # full-data rerun (configs/geoid_full.yaml): 3 models x 3 seeds, two at a time on Kaggle's 2 GPUs
    F="python -m floodseg.train --config ${FULL_CFG:-configs/geoid_full.yaml}"
    J=runs_full/jobs_train.txt; mkdir -p runs_full
    : > $J
    for s in 0 1 2; do echo "$F --seed $s --set run_name=mid_all model.fusion=mid ${EXTRA:-}" >> $J; done
    for s in 0 1 2; do echo "$F --seed $s --set run_name=early_all model.fusion=early ${EXTRA:-}" >> $J; done
    for s in 0 1 2; do echo "$F --seed $s --set run_name=s1_only model.fusion=early \"model.modalities=[s1_post,s1_pre]\" ${EXTRA:-}" >> $J; done
    python scripts/run_queue.py $J --gpus ${GPUS:-auto} --log runs_full/logs
    ;;
  full_eval)   # EVAL_ARGS default: 1000 non-overlapping chips per domain, spread over events
    E="python -m floodseg.evaluate --config ${FULL_CFG:-configs/geoid_full.yaml} ${EVAL_ARGS:---max-chips 1000 --grid 256 --num-workers 2}"
    J=results_full/jobs_eval.txt; mkdir -p results_full
    : > $J
    echo "$E --ckpt runs_full/mid_all_seed0/best.pt runs_full/mid_all_seed1/best.pt runs_full/mid_all_seed2/best.pt --out results_full/mid_all" >> $J
    echo "$E --ckpt runs_full/early_all_seed0/best.pt runs_full/early_all_seed1/best.pt runs_full/early_all_seed2/best.pt --out results_full/early_all" >> $J
    echo "$E --ckpt runs_full/s1_only_seed0/best.pt runs_full/s1_only_seed1/best.pt runs_full/s1_only_seed2/best.pt --out results_full/s1_only" >> $J
    echo "$E --methods otsu_global otsu_chip --shifts clean s1_speckle drop_s1_pre --out results_full/otsu" >> $J
    python scripts/run_queue.py $J --gpus ${GPUS:-auto} --log results_full/logs
    python scripts/summarize_results.py --results results_full --out results_full/summary --print-csv
    # report material: dataset statistics, qualitative figures (one chip per CEMS activation), training curves
    python scripts/dataset_stats.py --config ${FULL_CFG:-configs/geoid_full.yaml} --out results_full/dataset
    python scripts/make_figures.py --config ${FULL_CFG:-configs/geoid_full.yaml} --runs runs_full --curves runs_full \
        --csv none --out results_full/figures --n 5 --domains vietnam_geoid geoid_test_id geoid_heldout_2026
    for f in results_full/dataset/*.csv; do echo "===CSV $f==="; cat $f; echo "===END==="; done
    for f in runs_full/*_seed*/metrics.csv; do echo "===CSV $f==="; cat $f; echo "===END==="; done
    ;;
  ablate)   # Dec 2026 ablations, part 1: gates vs capacity (3 seeds each, same recipe as `full`)
    F="python -m floodseg.train --config ${FULL_CFG:-configs/geoid_full.yaml}"
    J=runs_full/jobs_ablate.txt; mkdir -p runs_full
    : > $J
    for s in 0 1 2; do echo "$F --seed $s --set run_name=mid_ungated model.fusion=mid model.gate=false ${EXTRA:-}" >> $J; done
    for s in 0 1 2; do echo "$F --seed $s --set run_name=early_r101 model.fusion=early model.encoder=resnet101 ${EXTRA:-}" >> $J; done
    python scripts/run_queue.py $J --gpus ${GPUS:-auto} --log runs_full/logs_ablate
    ;;
  ablate_nodrop)   # part 2: no modality dropout
    F="python -m floodseg.train --config ${FULL_CFG:-configs/geoid_full.yaml}"
    J=runs_full/jobs_nodrop.txt; mkdir -p runs_full
    : > $J
    for s in 0 1 2; do echo "$F --seed $s --set run_name=early_all_nodrop model.fusion=early train.modality_dropout=0 ${EXTRA:-}" >> $J; done
    for s in 0 1 2; do echo "$F --seed $s --set run_name=s1_only_nodrop model.fusion=early \"model.modalities=[s1_post,s1_pre]\" train.modality_dropout=0 ${EXTRA:-}" >> $J; done
    python scripts/run_queue.py $J --gpus ${GPUS:-auto} --log runs_full/logs_nodrop
    ;;
  ablate_eval)   # evaluate the ablations, and re-evaluate the main models for cloud severities and conformal re-splits.
    # VAL_ROOT pins the calibration chips to the same set as the main evaluation (part 0 only).
    VAL="data.val=[{name: chips, root: '${VAL_ROOT:-chips_in/**/floodseg-chips-part0/**/val_*.npz}', split: val, domain: geoid_val, exclude_tiles: data/subset/vietnam_tiles.txt}]"
    E="python -m floodseg.evaluate --config ${FULL_CFG:-configs/geoid_full.yaml} ${EVAL_ARGS:---max-chips 1000 --grid 256 --num-workers 2} --hist"
    CLOUDS="s2_clouds@0.1 s2_clouds@0.2 s2_clouds@0.6 s2_clouds@0.8 s2_clouds_masked@0.4"
    J=results_abl/jobs_eval.txt; mkdir -p results_abl
    : > $J
    ck() { echo runs_full/$1_seed0/best.pt runs_full/$1_seed1/best.pt runs_full/$1_seed2/best.pt; }
    for r in mid_ungated early_r101 early_all_nodrop; do
      echo "$E --ckpt $(ck $r) --methods single temp ensemble ensemble_temp --shifts clean only_s1 drop_s2_pre drop_dem drop_s1_pre s2_clouds s1_speckle misregister dem_noise $CLOUDS --out results_abl/$r --set \"$VAL\"" >> $J
    done
    echo "$E --ckpt $(ck s1_only_nodrop) --methods single temp ensemble ensemble_temp --shifts clean drop_s1_pre s1_speckle --out results_abl/s1_only_nodrop --set \"$VAL\"" >> $J
    for r in mid_all early_all; do
      echo "$E --ckpt $(ck $r) --methods ensemble ensemble_temp --shifts clean s2_clouds $CLOUDS --out results_abl/${r}_extra --set \"$VAL\"" >> $J
    done
    echo "$E --ckpt $(ck s1_only) --methods ensemble ensemble_temp --shifts clean --out results_abl/s1_only_extra --set \"$VAL\"" >> $J
    python scripts/run_queue.py $J --gpus ${GPUS:-auto} --log results_abl/logs
    for f in results_abl/*/results.csv; do echo "===CSV $f==="; cat $f; echo "===END==="; done || true
    ;;
  pixel_eval)   # Dec 2026 fix: re-run the main models so ECE, AUROC, AURC, selective IoU and conformal coverage use
    # pixels from every chip (before the fix the pixel sample filled after 100 of 125 batches; IoU was unaffected).
    VAL="data.val=[{name: chips, root: '${VAL_ROOT:-chips_in/**/floodseg-chips-part0/**/val_*.npz}', split: val, domain: geoid_val, exclude_tiles: data/subset/vietnam_tiles.txt}]"
    E="python -m floodseg.evaluate --config ${FULL_CFG:-configs/geoid_full.yaml} ${EVAL_ARGS:---max-chips 1000 --grid 256 --num-workers 2} --hist"
    J=results_pix/jobs_eval.txt; mkdir -p results_pix
    : > $J
    for r in mid_all early_all s1_only; do
      echo "$E --ckpt runs_full/${r}_seed0/best.pt runs_full/${r}_seed1/best.pt runs_full/${r}_seed2/best.pt --shifts clean s2_clouds --out results_pix/$r --set \"$VAL\"" >> $J
    done
    python scripts/run_queue.py $J --gpus ${GPUS:-auto} --log results_pix/logs
    for f in results_pix/*/results.csv results_pix/*/calibration.json; do echo "===CSV $f==="; cat $f; echo "===END==="; done || true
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
