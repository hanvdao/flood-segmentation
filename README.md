# flood-segmentation

Code for the CS399 study **Robust Multimodal Machine Learning for Flood Segmentation in Vietnam**:
fuse Sentinel-1 SAR, Sentinel-2 optical and elevation data to segment floods, and benchmark
how reliable the models' uncertainty is under out-of-distribution conditions.

Research questions the code is built to answer:
1. **Fusion.** Does adding optical and elevation data to SAR improve flood segmentation, and
   is early, mid-level (gated) or late fusion best?
2. **Uncertainty under shift.** Do single-pass softmax, temperature scaling, MC dropout and
   deep ensembles stay calibrated, and does their uncertainty flag errors, as data moves from
   seen events to new events (2026), new datasets, new countries and Vietnam?
3. **Robustness.** What happens when a modality is missing or degraded (clouds over S2, no
   pre-event SAR, speckle, misregistration, DEM noise), and does modality dropout help?

## Data

| Domain | Source | Role |
|---|---|---|
| GEOID-Flood train/val/test | [links-ads/geoid-flood](https://huggingface.co/datasets/links-ads/geoid-flood), 219 CEMS events, S1 pre/post, S2 pre, GLO-30 DEM, 3-class labels, CC BY 4.0 | training, in-distribution test |
| GEOID-Flood held-out | EMSR857-871 (Feb-Mar 2026) | temporal OOD |
| Sen1Floods11 test / Bolivia | GCS `sen1floods11`, CC BY 4.0, plus GLO-30 DEM we add | cross-dataset and unseen-country OOD |
| Vietnam | Typhoon Yagi (CEMS EMSR754) tiles if GEOID-Flood has them, else `scripts/vietnam/build_testset.py` with a reference flood map | target-region OOD |

All datasets produce one sample format (`floodseg/data/common.py`): `s1_post`, `s1_pre`,
`s2_pre`, `dem` (elevation, height above local low point, slope), an availability vector, and a
mask with 0 background, 1 permanent water, 2 flood, 255 ignore. Vietnam events are excluded
from training (`exclude_events: [EMSR754]`) so the Vietnam test stays unseen.

## Layout

```
floodseg/
  data/common.py        sample format, normalisation, DEM features, augmentation
  data/geoid.py         GEOID-Flood loader (+ `--check`, `--countries` inspection)
  data/sen1floods11.py  Sen1Floods11 loader with derived 3-class labels (JRC permanent water)
  data/vietnam.py       Vietnam study areas, labels, writer in GEOID layout
  models/fusion.py      EarlyFusion, MidFusion (gated, per-scale), LateFusion; modality dropout; MC dropout
  train.py              config-driven, AMP, resumable, ensemble seeds
  uncertainty.py        MC dropout / ensemble sampling, temperature scaling, ECE, NLL, Brier,
                        AUROC of uncertainty for errors, risk-coverage, split conformal
  shifts.py             missing modalities, clouds, speckle, misregistration, DEM noise
  evaluate.py           method x domain x shift benchmark -> results.csv
scripts/                downloads, DEM for Sen1Floods11, S2 statistics, experiment list, Vietnam builder
configs/                geoid_fusion.yaml (main), smoke.yaml
notebooks/kaggle_floodseg.ipynb  free Kaggle GPU, budget plan (main entry point)
notebooks/run_floodseg.ipynb    rented GPU / Colab, full plan
tests/                  synthetic GEOID-layout data, full train + evaluate run (pytest -q tests, ~30 s)
```

The earlier flood-routing version of the study is kept on the `routing-archive` branch.

## Quick start

```bash
pip install -r requirements.txt
pytest -q tests
bash scripts/download_geoid.sh sample data            # 1.3 GB
python -m floodseg.data.geoid --root data/geoid-flood --check
python -m floodseg.train --config configs/geoid_fusion.yaml --set train.epochs=1
bash scripts/run_experiments.sh core                    # then ensemble, ablation, eval
```

See `docs/RUN_GUIDE.md` for running on a rented GPU.

## Known gaps

* The GEOID-Flood loader follows the official loader's code but has not yet been run on the
  real files (Hugging Face is not reachable from where this was written). Run `--check` on the
  sample first.
* Whether GEOID-Flood contains EMSR754 (Typhoon Yagi, Vietnam) is unverified; `--countries`
  answers it.
* The Vietnam builder uses Planetary Computer GRD amplitude with a rough DN-to-sigma0
  conversion; compare its dB histogram with GEOID-Flood before using it.
* Sen1Floods11 S2 is L1C (top of atmosphere) and near the flood date, unlike GEOID-Flood's
  pre-event L2A: part of the cross-dataset shift, worth stating in the paper.
