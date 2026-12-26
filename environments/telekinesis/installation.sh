#!/usr/bin/env bash
set -euo pipefail

# Resolve repository and environment directories dynamically
ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${ENV_DIR}/../.." && pwd)"
VENV_DIR="${REPO_DIR}/.venv/telekinesis"

echo "Repo directory: ${REPO_DIR}"
echo "Environment directory: ${ENV_DIR}"
echo "Virtualenv directory: ${VENV_DIR}"

# 1. Install system dependencies
if command -v apt-get &> /dev/null; then
    sudo apt-get update && sudo apt-get install -y git ffmpeg
fi

# 2. Install uv if needed and create an isolated Python 3.12 virtual environment
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# 3. Create and activate an isolated Python 3.12 virtual environment
rm -rf "${VENV_DIR}"
uv venv "${VENV_DIR}" --python 3.12 --seed
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

# 3. Install PyTorch (CUDA 12.8) + Telekinesis Iris SAM3-LoRA + LeRobot/COCO helpers
#python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
#python -m pip install "telekinesis-ai[iris-sam3-lora]" pycocotools datasets huggingface_hub tqdm

uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install "telekinesis-ai[iris-sam3-lora]" pycocotools datasets huggingface_hub tqdm

echo "Telekinesis environment ready! Activate with: source ${VENV_DIR}/bin/activate"
