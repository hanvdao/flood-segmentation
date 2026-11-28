# Run guide (Colab)

## One-time setup (10 minutes)
1. In Google Drive create a folder `cs399` and upload `cs399-flood-routing.zip` into it.
2. Upload `notebooks/colab_train.ipynb` to Colab (File → Upload notebook).
3. Runtime → Change runtime type → T4 GPU.

## Order of runs

| Step | Notebook cells | Time (rough estimate, T4) | Output on Drive |
|---|---|---|---|
| Smoke test | 1-4 | 25 min (mostly download + prepare) | nothing kept |
| Baseline seed 0 | 5 | 2-4 h | `runs/sn8_unet_r34_seed0/` |
| Ensemble seeds 1-4 | 6 | 2-4 h each | `runs/sn8_unet_r34_seed{1..4}/` |
| Predict, calibrate, route | 7 | 30-60 min | `preds/`, `results/` |
| Sentinel-1 model | 8 | 1-2 h | `runs/s1_unet_r34_seed0/` |
| Vietnam scenes + roads | 8 | 10 min | `vietnam/` |

Times are estimates from the model size and data volume, not measurements. After epoch 0 the
training log prints seconds per epoch; multiply by 60 to see the real time and lower
`train.epochs` with `--set train.epochs=40` if needed.

## When Colab disconnects
Re-run the cells from the top. Data is downloaded and prepared again, and training resumes
from `last.pt` on Drive. Free Colab sessions end after a few hours of use and GPU access is not
guaranteed; a paid tier or a cloud VM avoids this but costs money.

## Running on a cloud VM instead
Any Linux VM with an NVIDIA GPU and CUDA PyTorch works with the same commands as in README
"Quick start". Put `runs/` on a persistent disk.

## Checks before trusting results
* `runs/*/metrics.csv`: validation IoU of flooded road (`val_score`) should rise well above 0.
* `results/calib_*.json`: edge-level ECE; compare single vs MC dropout vs ensemble.
* `results/routes_*/summary.csv`: look at the `shortest_flooded` stratum first: that is where
  planners differ. `safe` = share of planned routes that are truly dry.
