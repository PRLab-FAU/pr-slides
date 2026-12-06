#!/usr/bin/env bash
# Build the interactive companion book (GitHub Pages site) into build/site.
#   scripts/build_book.sh          # uses the chapter PDFs/PPTX already in chapters/ (make chapters, make pptx)
#   scripts/build_book.sh serve    # live preview on http://127.0.0.1:8000
# The slides are copied into book/slides/ (git-ignored) so the book can link to them.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p book/slides
cp chapters/*.pdf book/slides/ 2>/dev/null || echo "note: no chapter PDFs in chapters/ (run make chapters)"
cp chapters/*.pptx book/slides/ 2>/dev/null || echo "note: no chapter PPTX in chapters/ (run make pptx)"
if [ "${1:-}" = serve ]; then exec mkdocs serve; else mkdocs build --strict; fi
