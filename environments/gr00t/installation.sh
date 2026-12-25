#!/usr/bin/env bash
set -euo pipefail

# Resolve repository and environment directories dynamically
ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${ENV_DIR}/../.." && pwd)"
VENV_DIR="${REPO_DIR}/.venv/gr00t"
GR00T_DIR="${REPO_DIR}/third_party/gr00t"

echo "Repo directory: ${REPO_DIR}"
echo "Environment directory: ${ENV_DIR}"

# 1. Install system dependencies (ffmpeg is required for LeRobot video decoding)
if command -v apt-get &> /dev/null; then
    sudo apt-get update && sudo apt-get install -y ffmpeg git git-lfs build-essential
fi
git lfs install


if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# 3. Clone GR00T repo into third_party/gr00t and install into the same .venv
rm -rf "${GR00T_DIR}"
mkdir -p "$(dirname "${GR00T_DIR}")"
# Skip downloading large files during clone; we'll pull them later with git lfs pull
GIT_LFS_SKIP_SMUDGE=1 git clone --recurse-submodules https://github.com/MohammadWasil/Isaac-GR00T "${GR00T_DIR}"

# 4. Sync exact locked dependencies (torch, flash-attn, torchcodec, etc.) into .venv/gr00t
cd "${GR00T_DIR}"
git lfs pull --include="scripts/deployment/dgpu/wheels/*" # so that we can pull huge .whl files for torch, flash-attn, torchcodec, etc.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
# Automatically creates ${VENV_DIR} if it doesn't exist, reads pyproject.toml and uv.lock, and installs the exact pinned dependency tree 
UV_PROJECT_ENVIRONMENT="${VENV_DIR}" uv sync --python 3.12 --verbose

# 5. Verify installation
"${VENV_DIR}/bin/python" -c "import torch, gr00t; print('GR00T installed! CUDA available:', torch.cuda.is_available())"
"${VENV_DIR}/bin/python" "${GR00T_DIR}/gr00t/experiment/launch_finetune.py" --help > /dev/null
"${VENV_DIR}/bin/hf" --help > /dev/null

echo "Nvidia GR00T setup complete! Activate with: source ${VENV_DIR}/bin/activate"
