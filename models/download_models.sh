#!/usr/bin/env bash
set -euo pipefail

# Downloads local ONNX AI models for Clarix - AI Photo Enhancer.
# Usage:
#   ./models/download_models.sh                 # Downloads Real-ESRGAN (~4.6 MB)
#   ./models/download_models.sh --include-face  # Also downloads GFPGAN v1.4 FP16 (~162 MB)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INCLUDE_FACE=false

for arg in "$@"; do
  if [[ "$arg" == "--include-face" ]]; then
    INCLUDE_FACE=true
  fi
done

download_with_fallback() {
  local label="$1"
  local out="$2"
  shift 2

  if [[ -f "$out" ]] && [[ $(wc -c < "$out") -gt 500000 ]]; then
    echo "[OK] $label already exists: $out"
    return 0
  fi

  for url in "$@"; do
    echo "[Downloading] $label from $url ..."
    if curl -fL --progress-bar "$url" -o "$out"; then
      if [[ $(wc -c < "$out") -gt 500000 ]]; then
        echo "[Done] Saved $label -> $out"
        return 0
      fi
    fi
    rm -f "$out"
    echo "[Warn] Mirror failed, trying next..."
  done

  echo "[Error] All mirrors failed for $label" >&2
  return 1
}

download_with_fallback \
  "Real-ESRGAN General x4v3 (~4.6 MB)" \
  "$SCRIPT_DIR/realesr-general-x4v3.onnx" \
  "https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx" \
  "https://huggingface.co/Heliosoph/realesrgan-onnx/resolve/main/realesr-general-x4v3.onnx" \
  "https://huggingface.co/momoapps/optimix-models/resolve/main/realesr-general-x4v3.onnx"

if [[ "$INCLUDE_FACE" == true ]]; then
  download_with_fallback \
    "GFPGAN v1.4 FP16 (~162 MB)" \
    "$SCRIPT_DIR/gfpgan_1.4_w16.onnx" \
    "https://huggingface.co/openpixels-app/browser-models/resolve/main/gfpgan_1.4_w16.onnx" \
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx"
else
  echo "[Tip] Face Enhance (GFPGAN v1.4, ~162 MB) loads lazily via Hugging Face CDN."
  echo "      Pass --include-face to download it locally for offline testing."
fi
