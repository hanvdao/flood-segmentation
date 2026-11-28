# cs399-flood-routing

Code for the CS399 study **"Do uncertainty-aware routes beat routes that treat flood
predictions as certain?"** Predict flooded roads from satellite imagery, quantify the
uncertainty of those predictions, and feed it into route planning.

Two tracks share the same model, uncertainty and routing code:

| Track | Imagery | Labels | Role |
|---|---|---|---|
| **A. SpaceNet 8** | Maxar pre/post RGB, ~0.3-0.8 m (Germany 2021, Louisiana 2021) | road-level `flooded` tags | train and evaluate road-level flood prediction; main routing experiment with true per-road labels |
| **B. Vietnam** | Sentinel-1 VV/VH, 10 m (Hanoi and Thai Nguyen after Typhoon Yagi 2024, HCMC) | Sen1Floods11 for training; Yagi flood-extent maps / IRD HCMC observations for evaluation | required Vietnam case study: water probability on OSM roads, then the same routing comparison |

## Layout

```
floodroute/
  data/sn8.py          SpaceNet 8: label rasterising, post->pre warping, spatial split, dataset
  data/s1floods.py     Sen1Floods11 Sentinel-1 dataset
  models/unet.py       U-Net (own small one, or segmentation_models_pytorch encoders) with MC dropout
  train.py             config-driven training, AMP, resumable checkpoints, ensemble seeds
  predict.py           per-tile P(flooded | road) samples from MC dropout and/or ensembles
  temperature.py       temperature scaling
  calibrate.py         pixel- and edge-level ECE, Brier, reliability tables
  uncertainty.py       predictive entropy / mutual information, conformal threshold, ECE
  graph.py             road graph (SN8 annotations or OSM), per-edge flood probabilities
  routing.py           planners + execution with replanning
  route_experiment.py  OD-pair experiment on SN8, writes rows.csv and summary.csv
  vietnam.py           study areas, Otsu baseline, sliding-window scene prediction, reference masks
scripts/               downloads and data preparation, Vietnam end-to-end runner
configs/               sn8_baseline.yaml, s1floods_baseline.yaml, smoke_test.yaml
notebooks/colab_train.ipynb   run everything on a Colab GPU
tests/                 synthetic tests, no downloads (pytest -q tests)
```

## Planners compared (routing.py)

| Name | Uses | Idea |
|---|---|---|
| `shortest` | nothing | ignores floods |
| `deterministic` | point estimate | edge flooded iff p >= 0.5, taken as fact (**the "treat as certain" baseline**) |
| `expected_cost` | p | length + p x detour penalty |
| `chance_constrained` | p | shortest route with P(all edges dry) >= 1 - alpha (Lagrangian relaxation) |
| `cvar` | p samples | lowest CVaR of cost over correlated scenarios from MC/ensemble samples |
| `conformal` | calibrated p | drop edges whose conformal prediction set contains "flooded" |
| `min_risk` | p | most reliable route regardless of length |
| `oracle` | ground truth | best possible dry route (reference) |

Metrics: share of planned routes that are truly dry (safety), length relative to the oracle,
and, when the driver discovers flooded roads and replans, whether they arrive and how far they
drive. Pairs are stratified by whether the naive shortest route crosses a flooded road.

## Quick start

```bash
pip install -r requirements.txt
pytest -q tests                                                     # ~3 s, no downloads
bash scripts/download_spacenet8.sh data/raw/sn8 Germany_Training_Public
python scripts/prepare_sn8.py --raw data/raw/sn8 --out data/prepared/sn8
python -m floodroute.train --config configs/smoke_test.yaml        # CPU sanity check
python -m floodroute.train --config configs/sn8_baseline.yaml --seed 0   # GPU
python -m floodroute.predict --ckpt runs/sn8_unet_r34_seed0/best.pt --mc 20 --out preds/mcd
python -m floodroute.calibrate --pred preds/mcd --out results/calib_mcd.json
python -m floodroute.route_experiment --pred preds/mcd --out results/routes_mcd --pairs 400
```

On Colab, open `notebooks/colab_train.ipynb` and follow the cells (see docs/RUN_GUIDE.md).

## Data and licences

* SpaceNet 8: `s3://spacenet-dataset/spacenet/SN8_floods/` (public, no account), CC BY-SA 4.0.
* Sen1Floods11: `gs://sen1floods11` (public), CC BY 4.0.
* Sentinel-1 RTC / Sentinel-2 L2A: Microsoft Planetary Computer (no account for reading), Copernicus licence.
* OpenStreetMap roads via Overpass: ODbL.
* IRD HCMC flood observations, doi:10.23708/8Y16HU: reportedly CC BY-NC 4.0, not yet verified; download manually.
* Typhoon Yagi reference flood extents (UNOSAT / Copernicus EMS / Sentinel Asia): download manually; `vietnam.reference_mask` reads GeoTIFF or vector files.

## Known limitations to discuss in the paper

* SpaceNet 8 contains no Vietnam imagery; track A is trained and tested outside Vietnam.
* Track B works at 10 m: narrow urban streets are a few pixels wide and SAR misses water among
  buildings (double bounce), so urban road flooding in HCMC will be underestimated.
* `chance_constrained` and `deterministic` treat edges independently; `cvar` keeps the
  correlation that comes from the shared model error.
* Sen1Floods11 uses GRD sigma0, while the Vietnam download uses RTC gamma0 (terrain-flattened).
