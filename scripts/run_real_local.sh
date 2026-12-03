#!/usr/bin/env bash
# Run against REAL local models you own (vLLM on Ubuntu, or Ollama on a Mac). Not run by the author.
# Usage:  scripts/run_real_local.sh configs/vllm-ubuntu.yaml     (or configs/ollama-mac.yaml)
# Steps: reachability check -> tiny smoke campaign -> full campaign -> export samples for hand labeling.
set -euo pipefail
CFG="${1:?usage: $0 <campaign.yaml>}"
cd "$(dirname "$0")/.."
PRLAB=".venv/bin/prlab"
NAME="$(grep -E '^name:' "$CFG" | awk '{print $2}')"
echo "== 1. checking target and judges are local and answering"
$PRLAB check "$CFG"
echo "== 2. smoke run: 12 trials, 1 worker"
$PRLAB run "$CFG" --name "${NAME}-smoke" --workers 1 --max-trials 12
echo "== 3. full campaign (stop rule from the config)"
$PRLAB run "$CFG"
echo "== 4. sample search outputs for hand labeling (stays in data/local/, gitignored)"
$PRLAB export-labels --name "$NAME" --n 150
echo "Next: label data/local/to_label.jsonl by hand, add hand-written items so held-out >= 200,"
echo "then: $PRLAB calibrate $CFG --labels data/local/labels.jsonl --observed-rate <rate from summary>"
