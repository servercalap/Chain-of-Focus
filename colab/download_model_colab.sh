#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash download_model_colab.sh
#   bash download_model_colab.sh xintongzhang/CoF-rl-model-7b /content/models/cof-rl-7b
#
# Optional:
#   export HF_TOKEN=hf_xxx   # needed only for private/gated models

MODEL_ID="${1:-xintongzhang/CoF-sft-model-7b}"
TARGET_DIR="${2:-/content/models/${MODEL_ID##*/}}"

echo "[INFO] Installing dependencies..."
pip -q install -U "huggingface_hub[cli]" >/dev/null

if [[ -n "${HF_TOKEN:-}" ]]; then
  echo "[INFO] Logging into Hugging Face CLI..."
  huggingface-cli login --token "${HF_TOKEN}" --add-to-git-credential
fi

mkdir -p "${TARGET_DIR}"
echo "[INFO] Downloading ${MODEL_ID} -> ${TARGET_DIR}"
huggingface-cli download "${MODEL_ID}" \
  --local-dir "${TARGET_DIR}" \
  --local-dir-use-symlinks False

echo "[DONE] Model is ready at: ${TARGET_DIR}"

