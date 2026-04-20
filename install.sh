#!/usr/bin/env bash
# Install ComfyUI-Trellis2 on Linux + NVIDIA Ampere (sm_86, e.g. RTX 3090/3090 Ti/A6000).
#
# Upstream targets Windows + Blackwell (sm_120) with Python 3.11. This script
# installs the same node on Linux + Python 3.12 + torch 2.9.1+cu128, using:
#   - visualbruno's Torch270 wheels (actually sm_80/86/89/90 — despite the folder
#     name, ABI-compatible with torch 2.9 and not sm_120-locked like Torch291)
#   - nvdiffrast built from NVlabs source (Torch270 wheel has torch 2.7 ABI)
#   - the 10+ python deps missing from the node's requirements.txt
#   - a prebuilt flash-attn wheel matching torch 2.9 / cu12 / cp312
#
# Tested: RTX 3090 Ti, Ubuntu 24.04, NVIDIA driver 580 (CUDA 13), nvcc 12.0.
#
# Requires:
#   - uv (https://docs.astral.sh/uv/)
#   - git, curl
#   - nvcc on PATH (CUDA toolkit 12.x) — needed to JIT-build nvdiffrast
#   - a huggingface account with access to TRELLIS.2-4B (non-gated) and either
#     facebook/dinov3-vitl16-pretrain-lvd1689m (gated, Meta license) or one of
#     the community mirrors (e.g. camenduru/dinov3-vitl16-pretrain-lvd1689m).

set -euo pipefail

# ---------- defaults ----------
COMFYUI_DIR=""
VENV_DIR=""
MODELS_DIR=""
SKIP_MODELS=0
DINOV3_SOURCE="camenduru/dinov3-vitl16-pretrain-lvd1689m"   # ungated mirror
PYTHON_VERSION="3.12"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"
TORCH_VERSION="2.9.1"

usage() {
  cat <<EOF
Usage: $(basename "$0") --comfyui-dir DIR [options]

Required:
  --comfyui-dir DIR       Path to an existing ComfyUI checkout
                          (custom_nodes/ and models/ live here)

Options:
  --venv DIR              Python venv to install into. Created if missing.
                          Default: <comfyui-dir>/../.venv
  --models-dir DIR        Central models dir to symlink into ComfyUI/models/.
                          Default: <comfyui-dir>/models (no symlinks)
  --skip-models           Don't download DINOv3 / TRELLIS.2-4B weights
  --dinov3-source ID      HF repo id for DINOv3 weights
                          Default: $DINOV3_SOURCE (ungated mirror)
                          Use facebook/dinov3-vitl16-pretrain-lvd1689m for the
                          official gated repo (needs HF auth + license accept).
  --python VERSION        Python version for new venvs. Default: $PYTHON_VERSION
  -h, --help              Show this help

Environment:
  HF_TOKEN                Used for gated HF downloads (DINOv3 official).
                          Not needed with the default mirror.

Example:
  $(basename "$0") --comfyui-dir ~/ComfyUI --models-dir ~/models
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --comfyui-dir)    COMFYUI_DIR="$2"; shift 2 ;;
    --venv)           VENV_DIR="$2"; shift 2 ;;
    --models-dir)     MODELS_DIR="$2"; shift 2 ;;
    --skip-models)    SKIP_MODELS=1; shift ;;
    --dinov3-source)  DINOV3_SOURCE="$2"; shift 2 ;;
    --python)         PYTHON_VERSION="$2"; shift 2 ;;
    -h|--help)        usage; exit 0 ;;
    *)                echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$COMFYUI_DIR" ]]; then
  echo "Error: --comfyui-dir is required" >&2
  usage >&2
  exit 2
fi

COMFYUI_DIR="$(readlink -f "$COMFYUI_DIR")"
if [[ ! -d "$COMFYUI_DIR" ]]; then
  echo "Error: $COMFYUI_DIR is not a directory" >&2
  exit 1
fi

VENV_DIR="${VENV_DIR:-$(dirname "$COMFYUI_DIR")/.venv}"
VENV_DIR="$(readlink -f "$VENV_DIR" 2>/dev/null || echo "$VENV_DIR")"

# ---------- sanity checks ----------
for cmd in uv git curl nvcc; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "Error: '$cmd' not found on PATH" >&2; exit 1; }
done

if command -v nvidia-smi >/dev/null 2>&1; then
  cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')
  if [[ -n "$cap" && "$cap" != "86" && "$cap" != "80" && "$cap" != "89" && "$cap" != "90" ]]; then
    echo "WARNING: GPU compute capability is $cap; this script's wheels cover sm_80/86/89/90." >&2
    echo "         For Blackwell (sm_120) use upstream's Torch291 wheels instead." >&2
    read -r -p "Continue anyway? [y/N] " reply
    [[ "$reply" =~ ^[Yy] ]] || exit 1
  fi
fi

# ---------- create/use venv ----------
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "==> Creating venv at $VENV_DIR (python $PYTHON_VERSION)"
  uv venv --python "$PYTHON_VERSION" "$VENV_DIR"
fi

PY="$VENV_DIR/bin/python"
export VIRTUAL_ENV="$VENV_DIR"
UV="uv pip install --python $PY"

# ---------- torch first ----------
echo "==> Installing torch $TORCH_VERSION (cu128)"
$UV "torch==$TORCH_VERSION" torchvision torchaudio --index-url "$TORCH_INDEX"

# ---------- clone the custom node ----------
NODE_DIR="$COMFYUI_DIR/custom_nodes/ComfyUI-Trellis2"
if [[ ! -d "$NODE_DIR" ]]; then
  echo "==> Cloning ComfyUI-Trellis2"
  git clone --depth 1 https://github.com/visualbruno/ComfyUI-Trellis2 "$NODE_DIR"
fi

# ---------- prebuilt Ampere-compatible wheels (from upstream's Torch270 folder) ----------
# These are listed as "Torch270" but have ABI-stable symbols that load cleanly on
# torch 2.9.x and are compiled with sm_80/86/89/90 cubins — the right set for us.
WHEELS_BASE="https://github.com/visualbruno/ComfyUI-Trellis2/raw/main/wheels/Linux/Torch270"
echo "==> Installing sm_86-compatible prebuilt CUDA wheels"
$UV --force-reinstall --no-deps \
  "$WHEELS_BASE/cumesh-1.0-cp312-cp312-linux_x86_64.whl" \
  "$WHEELS_BASE/custom_rasterizer-0.1-cp312-cp312-linux_x86_64.whl" \
  "$WHEELS_BASE/flex_gemm-0.0.1-cp312-cp312-linux_x86_64.whl" \
  "$WHEELS_BASE/o_voxel-0.0.1-cp312-cp312-linux_x86_64.whl"

# ---------- nvdiffrast from source ----------
# The Torch270 nvdiffrast wheel has an undefined symbol on torch 2.9
# (_ZN3c104cuda9SetDeviceEa). Upstream is a source package that JITs at first
# use; it builds fine against torch 2.9.
echo "==> Building nvdiffrast from NVlabs source"
$UV --force-reinstall --no-deps --no-build-isolation \
  "nvdiffrast @ git+https://github.com/NVlabs/nvdiffrast.git"

# ---------- prebuilt flash-attention matching torch 2.9 / cu12 / cp312 ----------
FA_WHEEL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
echo "==> Installing flash-attn prebuilt"
$UV --no-deps "$FA_WHEEL"

# ---------- python deps the node actually needs but doesn't declare ----------
echo "==> Installing python deps missing from requirements.txt"
$UV \
  trimesh plyfile easydict lpips zstandard xatlas xxhash manifold3d shapely \
  transformers einops accelerate safetensors sentencepiece pyyaml \
  dghs-imgutils pip

# ---------- the node's own (partial) requirements.txt ----------
if [[ -f "$NODE_DIR/requirements.txt" ]]; then
  echo "==> Installing node's declared requirements.txt"
  $UV -r "$NODE_DIR/requirements.txt"
fi

# ---------- model paths ----------
if [[ -n "$MODELS_DIR" ]]; then
  MODELS_DIR="$(readlink -f "$MODELS_DIR")"
  mkdir -p "$MODELS_DIR/facebook" "$MODELS_DIR/microsoft"
  ln -sfn "$MODELS_DIR/facebook"  "$COMFYUI_DIR/models/facebook"
  ln -sfn "$MODELS_DIR/microsoft" "$COMFYUI_DIR/models/microsoft"
  echo "==> Symlinked $COMFYUI_DIR/models/{facebook,microsoft} -> $MODELS_DIR/..."
  TARGET_FACEBOOK="$MODELS_DIR/facebook/dinov3-vitl16-pretrain-lvd1689m"
  TARGET_MICROSOFT="$MODELS_DIR/microsoft/TRELLIS.2-4B"
else
  mkdir -p "$COMFYUI_DIR/models/facebook" "$COMFYUI_DIR/models/microsoft"
  TARGET_FACEBOOK="$COMFYUI_DIR/models/facebook/dinov3-vitl16-pretrain-lvd1689m"
  TARGET_MICROSOFT="$COMFYUI_DIR/models/microsoft/TRELLIS.2-4B"
fi

# ---------- model downloads ----------
if [[ "$SKIP_MODELS" == 1 ]]; then
  echo "==> Skipping model downloads (--skip-models)"
else
  HF="$VENV_DIR/bin/hf"
  if [[ ! -x "$HF" ]]; then
    # huggingface-hub installs as 'hf' in newer versions; older as 'huggingface-cli'
    HF="$VENV_DIR/bin/huggingface-cli"
  fi
  echo "==> Downloading DINOv3 from $DINOV3_SOURCE"
  "$HF" download "$DINOV3_SOURCE" --local-dir "$TARGET_FACEBOOK"

  echo "==> Downloading microsoft/TRELLIS.2-4B (16 GB)"
  "$HF" download microsoft/TRELLIS.2-4B --local-dir "$TARGET_MICROSOFT"
fi

echo
echo "==> Done."
echo "    Launch:  cd $COMFYUI_DIR && $PY main.py"
echo
echo "    Some optional workflows need additional models (e.g. Qwen-Image-Edit"
echo "    GGUF for the background-removal workflow). See the README."
