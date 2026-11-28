#!/usr/bin/env bash
# Sen1Floods11 hand-labelled chips (CC BY 4.0) from the public GCS bucket, no account:
# S1Hand, S2Hand, LabelHand, JRCWaterHand for the train/valid/test/bolivia splits (~446 chips).
#   bash scripts/download_sen1floods11.sh data/sen1floods11
set -euo pipefail
DEST=${1:-data/sen1floods11}
BASE=https://storage.googleapis.com/sen1floods11/v1.1
H=data/flood_events/HandLabeled
mkdir -p "$DEST/splits/flood_handlabeled"
for d in S1Hand S2Hand LabelHand JRCWaterHand; do mkdir -p "$DEST/$H/$d"; done
for s in train valid test bolivia; do
  curl -sSf -o "$DEST/splits/flood_handlabeled/flood_${s}_data.csv" "$BASE/splits/flood_handlabeled/flood_${s}_data.csv"
done
cat "$DEST"/splits/flood_handlabeled/*.csv | tr -d '\r' | cut -d, -f1 | sed 's/_S1Hand.tif//' | sort -u | while read -r c; do
  for d in S1Hand S2Hand LabelHand JRCWaterHand; do
    f="$DEST/$H/$d/${c}_${d}.tif"
    [ -s "$f" ] || echo "$BASE/$H/$d/${c}_${d}.tif -o $f"
  done
done | xargs -P 16 -n 3 curl -sSf
echo "chips: $(ls "$DEST/$H/S1Hand" | wc -l)"
