# Run guide: rented GPU

## Machine
* One NVIDIA GPU with 24 GB or more (e.g. RTX 4090, A10, L4, A5000). Mid and late fusion with
  four ResNet-34 encoders use more memory; lower `train.batch_size` or use `model.encoder=resnet18`.
* Disk: GEOID-Flood with the layers we use (S1 GRD, S2, DEM, label, cloud, validity) is a
  large part of the 329 GB full set. Run `bash scripts/download_geoid.sh list` for the exact
  size and get a volume about 1.5 times that. A persistent volume avoids downloading again.
* Prices change; compare providers when you are ready to rent. Nothing in this repo needs a
  paid account except the machine itself.

## Order
1. `git clone` the repo, `pip install -r requirements.txt`, `pytest -q tests`.
2. `bash scripts/download_geoid.sh sample data` and `python -m floodseg.data.geoid --root data/geoid-flood --check`.
   This is the first time the loader meets real files; fix anything here before the big download.
3. Full download (`main`, `heldout`), Sen1Floods11 and its DEM, `--countries` for Vietnam.
4. `scripts/compute_stats.py`, paste `s2_stats` into the config.
5. Smoke run on the GPU, read secs/epoch, then `scripts/run_experiments.sh core`, `ensemble`,
   `ablation`, `eval`. Use `tmux` so runs survive a closed laptop.

## Copying results back
`runs/*/metrics.csv` and `results/*/results.csv` are small; commit them or `scp` them. Keep
checkpoints (`*.pt`) off GitHub.
