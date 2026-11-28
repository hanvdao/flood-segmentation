#!/usr/bin/env bash
# Download the hand-labelled part of Sen1Floods11 (446 chips) from the public GCS bucket
# (no account needed). Licence: CC BY 4.0.
#   bash scripts/download_sen1floods11.sh data/raw/sen1floods11
set -euo pipefail
DEST=${1:-data/raw/sen1floods11}
BASE=https://storage.googleapis.com/sen1floods11/v1.1
mkdir -p "$DEST/splits/flood_handlabeled" "$DEST/data/flood_events/HandLabeled/S1Hand" "$DEST/data/flood_events/HandLabeled/LabelHand"
for s in train valid test bolivia; do
  curl -sSf -o "$DEST/splits/flood_handlabeled/flood_${s}_data.csv" "$BASE/splits/flood_handlabeled/flood_${s}_data.csv"
done
cat "$DEST"/splits/flood_handlabeled/*.csv | tr -d '\r' | sort -u | while IFS=, read -r s1 lab; do
  for pair in "S1Hand/$s1" "LabelHand/$lab"; do
    f="$DEST/data/flood_events/HandLabeled/$pair"
    [ -s "$f" ] || echo "$BASE/data/flood_events/HandLabeled/$pair -o $f"
  done
done | xargs -P 16 -n 3 curl -sSf
echo "S1 chips: $(ls "$DEST/data/flood_events/HandLabeled/S1Hand" | wc -l)"
