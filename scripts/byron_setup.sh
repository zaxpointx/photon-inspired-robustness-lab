#!/usr/bin/env bash
# One-command setup for a Linux PC with an NVIDIA GPU.
#   bash scripts/byron_setup.sh                 full setup + real-model smoke test
#   bash scripts/byron_setup.sh --plan-only     just show which models fit this GPU
#   bash scripts/byron_setup.sh --keep-running  leave the model servers up afterwards
#   bash scripts/byron_setup.sh --swap          target and judge take turns on the GPU (bigger target, slower)
#   bash scripts/byron_setup.sh --dry-run       no GPU, no installs: fake nvidia-smi + mock server
# Writes results/setup/report.md. That file is the thing to send back.
# Needs: Ubuntu, the NVIDIA driver (nvidia-smi works), internet for the first run.
set -euo pipefail
cd "$(dirname "$0")/.."

DRY=0
if [[ " $* " == *" --dry-run "* || " $* " == *" --mock "* ]]; then DRY=1; fi
if [[ "$(uname -s)" != "Linux" && $DRY == 0 ]]; then
  echo "This setup is for the Linux GPU PC. On a Mac, use the Ollama path in README.md." >&2
  exit 1
fi
if [[ $DRY == 0 ]] && ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found. Install the NVIDIA driver first: sudo ubuntu-drivers install, then reboot." >&2
  exit 1
fi

# uv makes the Python environments (official installer from astral.sh).
if ! command -v uv >/dev/null && [[ ! -x "$HOME/.local/bin/uv" ]]; then
  echo "Installing uv (Python environment tool) from astral.sh..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

# The lab's own environment (small, pinned). vLLM gets a separate one inside the setup.
if [[ ! -x .venv/bin/python ]]; then
  uv venv -q .venv --python 3.12
fi
uv pip install -q --python .venv/bin/python -r requirements.txt -r requirements-extras.txt \
  -r requirements-redis.txt -r requirements-deephyper.txt
uv pip install -q --python .venv/bin/python --no-deps -e .

exec .venv/bin/python -m prlab.gpusetup run "$@"
