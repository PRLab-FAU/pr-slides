#!/usr/bin/env bash
# Build one PDF per chapter, like the CI does, into chapters/<NN_name>.pdf.
#
#   scripts/build_chapters.sh                 # all chapters, 4 in parallel
#   scripts/build_chapters.sh 02_bayes_classifier 12_svm
#   JOBS=8 scripts/build_chapters.sh
#
# For every chapter a temporary main file build/pr-<chapter>.tex is generated from
# pr.tex with only that chapter's \input line enabled and the chapter's first
# \section{} title set as the subtitle of the title page. pr.tex is not changed.
set -euo pipefail
cd "$(dirname "$0")/.."

JOBS=${JOBS:-4}
mkdir -p build chapters

if [ $# -gt 0 ]; then
  CHAPTERS=("$@")
else
  CHAPTERS=($(grep -oE '\\input\{[0-9]{2}_[a-z0-9_]+\}' pr.tex | sed -E 's/\\input\{(.*)\}/\1/' | grep -v '^00_cover$'))
fi

build_one() {
  ch=$1
  [ -f "$ch.tex" ] || { echo "skip $ch (no $ch.tex)"; return 0; }
  # first \section{...} of the chapter (balanced braces, e.g. Na{\"i}ve Bayes)
  title=$(perl -ne 'if (/^[^%]*\\section\{((?:[^{}]|\{(?1)\})*)\}/) { print $1; exit }' "$ch.tex")
  # optional shorter title for the footer: a line "%% footer title: ..." in the chapter file
  short=$(perl -ne 'if (/^%% footer title:\s*(.*?)\s*$/) { print $1; exit }' "$ch.tex")
  [ -n "$short" ] || short=$title
  # enable only this chapter, and add the chapter title as subtitle (short form in the footer)
  TITLE="$title" SHORT="$short" CH="$ch" perl -pe '
    s/^\s*%\s*// if /\\input\{\Q$ENV{CH}\E\}/;
    s/^\\begin\{document\}/\\subtitle[$ENV{SHORT}]{$ENV{TITLE}}\n\\begin{document}/;
  ' pr.tex > "build/pr-$ch.tex"
  if latexmk -pdf -shell-escape -file-line-error -interaction=nonstopmode \
       -outdir=build -jobname="pr-$ch" "build/pr-$ch.tex" > "build/pr-$ch.build.log" 2>&1; then
    # copy, then rename: a PDF that is open in a viewer (e.g. while presenting) is replaced in one step
    # instead of being overwritten byte by byte, so the viewer never sees a half-written file
    cp "build/pr-$ch.pdf" "chapters/.$ch.pdf.tmp" && mv -f "chapters/.$ch.pdf.tmp" "chapters/$ch.pdf"
    echo "ok   $ch ($(pdfinfo "chapters/$ch.pdf" | awk '/^Pages/{print $2}') pages)"
  else
    echo "FAIL $ch (see build/pr-$ch.log)"
  fi
}
export -f build_one

printf '%s\n' "${CHAPTERS[@]}" | xargs -P "$JOBS" -I{} bash -c 'build_one {}'
