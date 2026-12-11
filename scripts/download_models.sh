#!/usr/bin/env bash
# ==============================================================================
# Download lightweight CPU-friendly ONNX models into ./models/ (mounted volume).
# Models are NEVER baked into the Docker image.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT_DIR}/models}"

mkdir -p "${MODELS_DIR}"

# 1. Background Removal: U2-Net-P (~4.7 MB, ultra-fast on CPU)
BG_MODEL_NAME="u2netp.onnx"
BG_MODEL_URL="${BG_MODEL_URL:-https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx}"

# 2. Monocular Depth: Depth Anything V2 Small (quantized/compact ONNX)
DEPTH_MODEL_NAME="depth_anything_v2_vits.onnx"
DEPTH_MODEL_URL="${DEPTH_MODEL_URL:-https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx}"

download_if_missing() {
    local target="$1"
    local url="$2"
    local label="$3"

    if [[ -f "${target}" && -s "${target}" ]]; then
        echo "[OK] ${label} already exists: ${target} ($(du -h "${target}" | cut -f1))"
        return 0
    fi

    echo "[DOWNLOAD] ${label} -> ${target}"
    local tmp_file="${target}.part"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --retry-delay 2 --progress-bar -o "${tmp_file}" "${url}"
    elif command -v wget >/dev/null 2>&1; then
        wget --tries=3 -O "${tmp_file}" "${url}"
    else
        echo "[ERROR] Neither curl nor wget is installed." >&2
        return 1
    fi

    mv "${tmp_file}" "${target}"
    echo "[DONE] ${label} saved ($(du -h "${target}" | cut -f1))"
}

echo "Models directory: ${MODELS_DIR}"
download_if_missing "${MODELS_DIR}/${BG_MODEL_NAME}" "${BG_MODEL_URL}" "BG Remover (u2netp.onnx)"
download_if_missing "${MODELS_DIR}/${DEPTH_MODEL_NAME}" "${DEPTH_MODEL_URL}" "Depth Estimator (depth_anything_v2_vits.onnx)"

echo "All ONNX models ready in ${MODELS_DIR}."
