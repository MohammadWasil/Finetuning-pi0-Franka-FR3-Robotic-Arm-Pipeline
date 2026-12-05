#!/usr/bin/env bash
set -euo pipefail

# Resolve repository and environment directories dynamically
ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${ENV_DIR}/../.." && pwd)"
VENV_DIR="${REPO_DIR}/.venv/smolvla"
LEROBOT_DIR="${REPO_DIR}/third_party/lerobot"

echo "Repo directory: ${REPO_DIR}"
echo "Environment directory: ${ENV_DIR}"

# 1. Install system dependencies (ffmpeg is required for LeRobot video decoding)
if command -v apt-get &> /dev/null; then
    sudo apt-get update && sudo apt-get install -y ffmpeg git build-essential
fi

# 2. Install uv
python3 -m pip install -q --upgrade pip uv

# 3. Clone forked lerobot into third_party/lerobot
rm -rf "${LEROBOT_DIR}"
mkdir -p "$(dirname "${LEROBOT_DIR}")"
git clone git@github.com:MohammadWasil/lerobot.git "${LEROBOT_DIR}"

# 4. Sync exact locked dependencies from lerobot's pyproject.toml/uv.lock into venvs/smolvla
cd "${LEROBOT_DIR}"
UV_PROJECT_ENVIRONMENT="${VENV_DIR}" uv sync --extra smolvla --extra dataset --extra training --python 3.12

# 5. Verify installation
"${VENV_DIR}/bin/python" -c "import torch, lerobot; print('CUDA available:', torch.cuda.is_available())"
"${VENV_DIR}/bin/lerobot-train" --help > /dev/null
"${VENV_DIR}/bin/hf" --help > /dev/null

echo "SmolVLA setup complete! Activate with: source ${VENV_DIR}/bin/activate"
