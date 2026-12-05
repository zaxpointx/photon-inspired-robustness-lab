#!/bin/bash
# Build the manual PDF: charts, diagrams, a first pass to find section pages, then the final PDF.
set -e
cd "$(dirname "$0")"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
render() {
  "$CHROME" --headless --disable-gpu --allow-file-access-from-files --no-pdf-header-footer \
    --generate-pdf-document-outline --print-to-pdf="$2" "file://$PWD/$1" 2>/dev/null
}
../../.venv-lab/bin/python make_charts.py >/dev/null 2>&1
python3 make_diagrams.py | grep -v "written to" || true
python3 layout.py manual.html _layout.html && true
render _layout.html _pass1.pdf
python3 toc_pages.py _pass1.pdf _layout.html _built.html
render _built.html Photon-Lab-Manual.pdf
rm -f _pass1.pdf _built.html _layout.html
echo "wrote $PWD/Photon-Lab-Manual.pdf ($(pdfinfo Photon-Lab-Manual.pdf | awk '/Pages/{print $2}') pages)"
