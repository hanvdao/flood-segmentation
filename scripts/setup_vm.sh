#!/usr/bin/env bash
# One-time setup on a rented GPU machine (RunPod / Vast.ai / Lambda; any Ubuntu image with
# CUDA + PyTorch, e.g. RunPod's "PyTorch 2.x" template). Run from the persistent volume:
#   cd /workspace            # RunPod network volume mount (Vast/Lambda: any persistent dir)
#   GITHUB_TOKEN=<fine-grained read token for hanvdao/flood-segmentation> bash setup_vm.sh
# or copy this file there first:  curl -O <raw URL>  (private repo: use the token)
set -euo pipefail
WORK=${WORK:-$PWD}
cd "$WORK"
if [ ! -d flood-segmentation ]; then
  if [ -n "${GITHUB_TOKEN:-}" ]; then
    git clone "https://x-access-token:${GITHUB_TOKEN}@github.com/hanvdao/flood-segmentation.git"
    git -C flood-segmentation remote set-url origin https://github.com/hanvdao/flood-segmentation.git
  else
    git clone https://github.com/hanvdao/flood-segmentation.git   # prompts for credentials if private
  fi
fi
cd flood-segmentation
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0)) if torch.cuda.is_available() else print('No GPU visible: fine for downloading data on a CPU pod, not for training')"
command -v pip >/dev/null || { echo "pip missing: use an image with Python 3.10+ and PyTorch"; exit 1; }
python -c "import torch" 2>/dev/null || pip install -q torch
pip install -q -r requirements.txt
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux) || true
python -m pytest -q tests
mkdir -p data runs results
echo "Free disk here:"; df -h "$WORK" | tail -1
cat <<MSG

Ready. Next (inside tmux so runs survive disconnects:  tmux new -s fs):
  bash scripts/download_geoid.sh sample data && python -m floodseg.data.geoid --root data/geoid-flood --check
  bash scripts/download_geoid.sh list
MSG
