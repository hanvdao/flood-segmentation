#!/usr/bin/env bash
# Download GEOID-Flood (CC BY 4.0) with the authors' own script (MIT), from Hugging Face.
#   bash scripts/download_geoid.sh sample      # 1.3 GB, two EMSR712 AoIs, all layers: check the loader first
#   bash scripts/download_geoid.sh heldout     # ~10 GB temporal OOD test set (EMSR857-871), S1 GRD + S2 + DEM + label
#   bash scripts/download_geoid.sh main        # main tree, layers we use (S1 GRD, S2, DEM, label, cloud, validity)
#   bash scripts/download_geoid.sh list        # sizes only
# Needs: pip install huggingface_hub pandas pyarrow ; disk: main tree with these layers is large (check `list`).
set -euo pipefail
WHAT=${1:-sample}
DEST=${2:-data}
TOOLS=${TOOLS:-tools/geoid-flood}
if [ ! -d "$TOOLS" ]; then git clone --depth 1 https://github.com/links-ads/geoid-flood "$TOOLS"; fi
LAYERS="s1grd s2l2a dem label cloudmask validity"
case "$WHAT" in
  sample)  python "$TOOLS/scripts/get_data.py" --sample --dest "$DEST" ;;
  heldout) python "$TOOLS/scripts/get_data.py" --dest "$DEST" --tree geoid-flood-heldout --layer $LAYERS ;;
  main)    python "$TOOLS/scripts/get_data.py" --dest "$DEST" --tree geoid-flood --layer $LAYERS --workers 4 ;;
  list)    python "$TOOLS/scripts/get_data.py" --list --layer $LAYERS ;;
  *) echo "unknown: $WHAT"; exit 1 ;;
esac
