#!/bin/bash
# Build the manual PDF: charts, diagrams, a first pass to find section pages, then the final PDF.
set -e
cd "$(dirname "$0")"
# ./build.sh builds the report (white pages, one color per part); ./build.sh dark builds the dark edition.
export PHOTON_THEME="${1:-light}"
OUTPDF=Photon-Lab-Manual.pdf
[ "$PHOTON_THEME" = dark ] && OUTPDF=Photon-Lab-Manual-Dark.pdf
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
render _built.html "$OUTPDF"
rm -f _pass1.pdf _built.html _layout.html
# The research record: the full research files, whole, in the same design.
RESEARCH="${PHOTON_RESEARCH:-$HOME/Documents}"
if [ -f "$RESEARCH/photon-full-research.md" ]; then
  RECPDF=Photon-Research-Record.pdf
  [ "$PHOTON_THEME" = dark ] && RECPDF=Photon-Research-Record-Dark.pdf
  python3 research_md.py _record.html "$RESEARCH/photon-full-research.md" "$RESEARCH/photon-judge-research.md"
  render _record.html _rpass1.pdf
  python3 toc_pages.py _rpass1.pdf _record.html _rbuilt.html
  render _rbuilt.html "$RECPDF"
  rm -f _record.html _rpass1.pdf _rbuilt.html
  echo "wrote $PWD/$RECPDF ($(pdfinfo "$RECPDF" | awk '/Pages/{print $2}') pages)"
fi
echo "wrote $PWD/$OUTPDF ($(pdfinfo "$OUTPDF" | awk '/Pages/{print $2}') pages)"
