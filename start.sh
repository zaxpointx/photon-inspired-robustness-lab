#!/usr/bin/env bash
# One command for the whole prototype, on macOS or Linux (Ubuntu and friends).
#
#   ./start.sh                     small models, quick run (about 7 GB of downloads the first time, 10-25 min)
#   ./start.sh --mode full         seed tests first, then search until it plateaus (1-3 hours)
#   ./start.sh --tier medium       the bigger models of the first Mac runs (about 27 GB, wants 32 GB+)
#   ./start.sh --tier mock         no models at all: tests the plumbing in seconds
#   ./start.sh --yes --no-open     no questions, don't open a browser (for scripts and CI)
#
# It sets up Python (.venv-lab), makes sure Ollama is installed and running, then runs
# `prlab up`, which downloads the models, runs the search, checks the numbers, tries a
# harmless fix and writes results/<run>/report.html. Everything stays on this computer.
set -euo pipefail
cd "$(dirname "$0")"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\n!! %s\n' "$*" >&2; exit 1; }
OS="$(uname -s)"

TIER=small
prev=""
for arg in "$@"; do
  case "$prev" in --tier) TIER="$arg" ;; esac
  case "$arg" in --tier=*) TIER="${arg#--tier=}" ;; esac
  prev="$arg"
done
YES=0
for arg in "$@"; do [ "$arg" = "--yes" ] && YES=1; done

ask() {  # ask "question" -> 0 for yes
  [ "$YES" = 1 ] && return 0
  [ -t 0 ] || return 1
  read -r -p "$1 [y/N] " reply
  case "$reply" in y|Y|yes|YES) return 0 ;; *) return 1 ;; esac
}

# ---------------------------------------------------------------- Python 3.10+
find_python() {
  for p in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
      echo "$p"; return 0
    fi
  done
  return 1
}

PY=.venv-lab/bin/python
if [ ! -x "$PY" ]; then
  SYS_PY="$(find_python)" || {
    if [ "$OS" = Darwin ]; then
      die "Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/ (or: brew install python@3.12), then run this again."
    else
      die "Python 3.10 or newer is needed. On Ubuntu: sudo apt install python3 python3-venv   then run this again."
    fi
  }
  say "Setting up the lab's Python environment (one time, about a minute)"
  "$SYS_PY" -m venv .venv-lab 2>/dev/null || {
    rm -rf .venv-lab
    die "Couldn't create a Python environment. On Ubuntu: sudo apt install python3-venv   then run this again."
  }
fi

STAMP=.venv-lab/.prlab-installed
WANT="$(cat requirements.txt pyproject.toml | cksum | cut -d' ' -f1)"
if [ "$(cat "$STAMP" 2>/dev/null || true)" != "$WANT" ]; then
  say "Installing the lab's Python packages"
  if command -v uv >/dev/null 2>&1; then
    uv pip install -q --python "$PY" -r requirements.txt
    uv pip install -q --python "$PY" --no-deps -e .
  else
    "$PY" -m pip --version >/dev/null 2>&1 || "$PY" -m ensurepip -q >/dev/null 2>&1 || \
      die "This Python environment has no pip. Delete the .venv-lab folder and run this again."
    "$PY" -m pip install -q -r requirements.txt
    "$PY" -m pip install -q --no-deps -e .
  fi
  echo "$WANT" > "$STAMP"
fi

# ---------------------------------------------------------------- Ollama (not needed for the mock)
OLLAMA_URL=http://127.0.0.1:11434
ollama_up() { "$PY" -c "import urllib.request; urllib.request.urlopen('$OLLAMA_URL/api/tags', timeout=2)" >/dev/null 2>&1; }

if [ "$TIER" != mock ]; then
  if ! command -v ollama >/dev/null 2>&1; then
    if [ "$OS" = Darwin ] && [ -x /Applications/Ollama.app/Contents/Resources/ollama ]; then
      export PATH="/Applications/Ollama.app/Contents/Resources:$PATH"
    elif [ "$OS" = Darwin ]; then
      die "Ollama isn't installed. Download it from https://ollama.com/download (drag it to Applications, open it once), then run this again."
    else
      say "Ollama isn't installed"
      echo "The official installer is:  curl -fsSL https://ollama.com/install.sh | sh   (asks for your password)"
      command -v curl >/dev/null 2>&1 || die "curl is needed for the installer. On Ubuntu: sudo apt install curl   then run this again."
      if ask "Run it now?"; then
        curl -fsSL https://ollama.com/install.sh | sh
      else
        die "Install Ollama (command above), then run this again."
      fi
    fi
  fi

  # A fresh install (or a service still booting) may need a few seconds before it answers.
  for _ in $(seq 1 10); do ollama_up && break; sleep 1; done
  if ! ollama_up; then
    say "Starting Ollama"
    mkdir -p runs
    if [ "$OS" = Darwin ]; then
      open -a Ollama 2>/dev/null || (nohup ollama serve > runs/ollama-serve.log 2>&1 &)
    else
      # Loopback only: the lab refuses model servers on any other address.
      OLLAMA_HOST=127.0.0.1:11434 nohup ollama serve > runs/ollama-serve.log 2>&1 &
    fi
    for _ in $(seq 1 30); do ollama_up && break; sleep 1; done
    ollama_up || die "Ollama didn't start. Linux: try  sudo systemctl start ollama  (log: runs/ollama-serve.log)"
  fi
  echo "Ollama $(ollama --version 2>/dev/null | grep -Eo '[0-9]+\.[0-9]+\.[0-9]+' | head -1) is running on $OLLAMA_URL"
fi

# ---------------------------------------------------------------- the run
exec "$PY" -m prlab up "$@"
