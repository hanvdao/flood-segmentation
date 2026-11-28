#!/usr/bin/env bash
# Download SpaceNet 8 from the public AWS bucket (no account needed). Licence: CC BY-SA 4.0.
#   bash scripts/download_spacenet8.sh data/raw/sn8                            # all three AOIs (~7.3 GB of tarballs)
#   bash scripts/download_spacenet8.sh data/raw/sn8 Germany_Training_Public    # one AOI
set -euo pipefail
DEST=${1:-data/raw/sn8}
shift || true
AOIS=${*:-"Germany_Training_Public Louisiana-East_Training_Public Louisiana-West_Test_Public"}
BUCKET=s3://spacenet-dataset/spacenet/SN8_floods/tarballs
mkdir -p "$DEST"
for aoi in $AOIS; do
  if [ -d "$DEST/$aoi" ]; then echo "$aoi already extracted"; continue; fi
  aws s3 cp --no-sign-request "$BUCKET/$aoi.tar.gz" "$DEST/"
  tar -xzf "$DEST/$aoi.tar.gz" -C "$DEST"
  rm -f "${DEST:?}/${aoi:?}.tar.gz"
done
ls "$DEST"
