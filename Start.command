#!/usr/bin/env bash
# Double-click this on a Mac to run the prototype (small models, quick run).
# The first time, macOS may say it can't be opened: right-click it, choose Open, then Open.
cd "$(dirname "$0")"
./start.sh "$@"
status=$?
echo
if [ $status -eq 0 ]; then
  echo "Done. The results page should be open in your browser (its path is printed above)."
else
  echo "Something went wrong (exit code $status). The message above says what to do."
fi
read -r -p "Press Enter to close this window. " _
exit $status
