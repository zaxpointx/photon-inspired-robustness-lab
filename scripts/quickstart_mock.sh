#!/usr/bin/env bash
# GPU-free end-to-end demo: install, start the mock server, run tests and a short campaign.
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v uv >/dev/null; then
  uv venv -q .venv && uv pip install -q --python .venv/bin/python -r requirements.txt -r requirements-extras.txt
  uv pip install -q --python .venv/bin/python --no-deps -e .
else
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt -r requirements-extras.txt
  .venv/bin/pip install -q --no-deps -e .
fi
.venv/bin/python -m pytest -q
.venv/bin/prlab mock-server --port 8099 > /tmp/prlab-mock.log 2>&1 &
MOCK=$!
trap 'kill $MOCK' EXIT
sleep 1
.venv/bin/prlab run configs/mock.yaml
.venv/bin/prlab compare configs/mock.yaml --samplers tpe random qmc --seeds 0 1 2 --budget 40
echo "Results are in results/ (aggregate only). Raw transcripts are in runs/ (gitignored)."
