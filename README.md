# Pattern Recognition – Lecture Slides and Interactive Companion

Slides of the lecture **Pattern Recognition** at Friedrich-Alexander-Universität Erlangen-Nürnberg
([Pattern Recognition Lab](https://lme.tf.fau.de/), Prof. Andreas Maier), together with an **interactive companion book**
that has a chapter with live demos for every slide deck.

**→ [Interactive companion book](https://prlab-fau.github.io/pr-slides/)** — explanations, interactive demos, and the
slides of every chapter as PDF and as PowerPoint with speaker notes.

Video recordings: [YouTube playlist](https://www.youtube.com/playlist?list=PLpOGQvPCDQzsWvT_bqmexrJ359RTQQuMO).

## Contents

| Chapter | Topic |
|---|---|
| 00 | Organization |
| 01 | Introduction |
| 02 | Pattern Recognition Basics (Bayes classifier) |
| 03, 04 | Logistic Regression I, II |
| 05 | Naïve Bayes |
| 06, 07 | Discriminant Analysis I, II (LDA, PCA, regression) |
| 08 | Norms and Norm Dependent Linear Regression |
| 09 | Rosenblatt's Perceptron |
| 10 | Multi-Layer Perceptrons |
| 11, 13 | Optimization, Duality in Optimization |
| 12, 14 | Support Vector Machines I, II |
| 15 | Kernels |
| 16 | Laplacian Support Vector Machines |
| 17, 18 | The EM Algorithm, Adaptive Segmentation of MRI Data |
| 19 | Independent Component Analysis |
| 20 | Model Assessment |
| 21 | AdaBoost |

## Repository layout

| Path | What |
|---|---|
| `NN_name.tex` | one slide deck per chapter (LaTeX beamer, FAU 16:9 corporate design in `styles/`, `template-art/`) |
| `pr.tex`, `commands.tex` | main file and shared macros |
| `book/` | the companion book: chapter pages (`book/chapters/`), demos (`book/demos/`), demo library (`book/assets/prdemo.js`), page theme (`book/theme/`) |
| `scripts/` | build scripts (chapter PDFs, PowerPoint, book) and checks |
| `programming-exercises/` | slides of the programming exercise (Python toolbox); its interactive version is in the book |
| `.github/workflows/pages.yml` | CI: builds slides, PowerPoint and book, publishes them on GitHub Pages |

## Building

Requirements: a current TeX Live (2023 or newer) with `latexmk`; Python 3 with `pymupdf` and `python-pptx` for the
PowerPoint files; `mkdocs` and `pymdown-extensions` for the book (`pip install -r book/requirements.txt`).

    make chapters                                 # all chapter PDFs -> chapters/NN_name.pdf
    scripts/build_chapters.sh 12_svm 15_kernels   # selected chapters
    make pptx                                     # PDFs, then chapters/NN_name.pptx with speaker notes
    scripts/build_book.sh                         # book (with the slides) -> build/site
    scripts/build_book.sh serve                   # live preview on http://127.0.0.1:8000

Every push to `main` runs the same steps on GitHub Actions and publishes the result.

## Writing slides

- **Speaker notes:** comment lines starting with `%>` directly above a `\begin{frame}` are the notes of that frame. LaTeX
  ignores them; `scripts/build_pptx.py` puts them into the notes of the PowerPoint slides.
  `python3 scripts/check_notes.py` lists frames without notes.
- **Link to a demo:** `\demolink{09_perceptron}{perceptron-learning}` inside a frame prints a small
  "▶ Interactive demo" link in the slide corner that opens that section of the book.
- **Geek Breaks:** optional deep dives, `\begin{frame}[t,geekbreak]{\geekbreak}{<subtitle>}` (see `commands.tex`).
- **Footer title:** if a chapter title is too long for the footer, add `%% footer title: <short title>` below its
  `\section{...}`.
- **Layout check:** `python3 scripts/contact_sheets.py chapters/12_svm.pdf out/` renders labelled page overviews.

## Writing the book

See [`book/AUTHORING.md`](book/AUTHORING.md) and [`book/PLAN.md`](book/PLAN.md). A demo is a small ES module
(`export function mount(el, PR)`) without dependencies; `node book/check_demos.mjs` mounts every demo headlessly.

## Licence

- Slides, figures and texts: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
  Please keep a reference to this repository and the authors (Niemann, Hornegger, Hahn, Steidl, Nöth, Seitz, Rodriguez,
  Das and Maier) when you reuse them.
- Source code (build scripts, demos, book theme): MIT licence, see [`LICENSE`](LICENSE).
- The logos of FAU and of the Pattern Recognition Lab are not covered by these licences.

Earlier release (winter term 2020/21): [doi:10.5281/zenodo.4429576](https://doi.org/10.5281/zenodo.4429576).
