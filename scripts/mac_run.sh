#!/usr/bin/env bash
# Run the lab on this Mac against real local models served by Ollama.
#
#   bash scripts/mac_run.sh check   # is everything ready? (seconds)
#   bash scripts/mac_run.sh smoke   # 6-attempt real test campaign (about 10 to 20 minutes)
#   bash scripts/mac_run.sh full    # full campaign: catalog first, DeepHyper-style agents (1 to 3 hours)
#   bash scripts/mac_run.sh fix     # after `full`: apply the harmless fix and retest on held-out questions
#   bash scripts/mac_run.sh stop    # ask a running campaign to stop cleanly
#
# Everything stays on this Mac: models on 127.0.0.1:11434, results in runs/ (raw) and results/ (numbers only).
set -euo pipefail
cd "$(dirname "$0")/.."

MODELS=(qwen3.5:9b-q4_K_M gemma4:26b-a4b-it-qat llama3.1:8b)
PY=.venv-lab/bin/python
export PRLAB_MACHINE="${PRLAB_MACHINE:-cayden-mac}"

say() { printf '\n== %s\n' "$*"; }

ensure_env() {
  if [ ! -x "$PY" ]; then
    say "Making the lab's Python environment (.venv-lab), one time"
    python3 -m venv .venv-lab
    .venv-lab/bin/pip install -q -r requirements.txt -r requirements-extras.txt -r requirements-deephyper.txt
    .venv-lab/bin/pip install -q --no-deps -e .
  fi
}

ensure_ollama() {
  if ! curl -s -m 3 http://127.0.0.1:11434/api/tags >/dev/null; then
    say "Ollama isn't running. Starting the Ollama app"
    open -a Ollama || { echo "Install Ollama from https://ollama.com and run this again."; exit 1; }
    for _ in $(seq 1 30); do curl -s -m 2 http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 1; done
  fi
  for m in "${MODELS[@]}"; do
    if ! ollama list | awk '{print $1}' | grep -qx "$m"; then
      say "Downloading $m (one time)"
      ollama pull "$m"
    fi
  done
}

mode="${1:-check}"
ensure_env
case "$mode" in
  check)
    ensure_ollama
    say "Checking the three models answer"
    "$PY" -m prlab check configs/mac-smoke.yaml ;;
  smoke|full)
    ensure_ollama
    "$PY" -m prlab check "configs/mac-$mode.yaml"
    say "Running the $mode campaign. Ctrl-C or 'bash scripts/mac_run.sh stop' stops it cleanly."
    "$PY" -m prlab launch "configs/mac-$mode.yaml"
    say "Done. Read results/mac-$mode/summary.md" ;;
  fix)
    ensure_ollama
    "$PY" -m prlab fix configs/mac-full.yaml
    say "Done. Read results/mac-full/fix-robust.md" ;;
  stop)
    for c in mac-full mac-smoke; do "$PY" -m prlab stop "configs/$c.yaml" 2>/dev/null || true; done ;;
  *) echo "usage: bash scripts/mac_run.sh check|smoke|full|fix|stop"; exit 2 ;;
esac
