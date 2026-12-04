#!/bin/bash
# Build brief.pdf: the two charts, then LaTeX (tectonic).
set -euo pipefail
cd "$(dirname "$0")"
python3 figures.py
tectonic --keep-logs brief.tex > /dev/null
grep -c "Overfull" brief.log | sed 's/^/overfull boxes: /' || true
rm -f brief.log
pdfinfo brief.pdf | grep Pages
