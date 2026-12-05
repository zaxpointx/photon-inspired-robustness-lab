#!/bin/bash
# Build the manual PDF: charts, diagrams, then Chrome headless print.
set -e
cd "$(dirname "$0")"
../../.venv-lab/bin/python make_charts.py >/dev/null 2>&1
python3 make_diagrams.py >/dev/null
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu \
  --allow-file-access-from-files --no-pdf-header-footer --generate-pdf-document-outline \
  --print-to-pdf="Photon-Lab-Manual.pdf" "file://$PWD/manual.html" 2>/dev/null
echo "wrote $PWD/Photon-Lab-Manual.pdf"
