# Authoring guide: chapter pages and demos of the companion book

Repository: /Users/maier/Documents/code/lecture-slides. Read `book/PLAN.md` (architecture, demo inventory) first, then
study the finished reference chapter: `book/chapters/09_perceptron.md` and its demos in `book/demos/09_perceptron/`,
plus `book/exercises/knn-toolbox.md` / `book/demos/exercises/knn.js`. The demo library is `book/assets/prdemo.js` -- read
it; use its helpers instead of writing your own canvas code.

## What you own

Only the files of YOUR chapters: `book/chapters/<NN_name>.md` (currently a stub: replace it), `book/demos/<NN_name>/*.js`,
and in `<NN_name>.tex` only the added `\demolink{...}{...}` lines. Do NOT edit any other file (not prdemo.js, not the
theme, not mkdocs.yml, not commands.tex, not other chapters). Do NOT run git commit / stash / checkout / reset / push --
other authors work in the same checkout at the same time. If you need a helper the library lacks, write it inside your
demo file.

## The chapter page

Structure (as in 09_perceptron.md):

1. `# NN · Title` and the slide-links block (keep it from the stub).
2. `!!! abstract "In this chapter"` -- 3-5 bullets with the key results.
3. One `## Section {#anchor}` per concept, in the order of the slides. Each: 1-3 short paragraphs that explain the idea in
   plain words (students with weak maths background!) with the key formula, then the demo
   `<div class="pr-demo" data-demo="NN_name/demo"></div>`, then **Try this:** 2-3 concrete experiments, then
   `*Slides: <exact frame titles>*`.
4. `## Check your understanding` with 3-6 `??? question "..."` blocks (indented answer).

Cover ALL concepts of the deck, also the basic ones -- every section of the slides should map to a section here (a short
section without a demo is fine for purely historical or organizational content). Typically 4-8 demos per chapter.
Notation as on the slides: bold vectors `\boldsymbol x`, `\boldsymbol\alpha`, matrices `\mathbf A`, m samples, d features,
K classes, transposes `x^T y` for inner products. Maths: inline `\( ... \)`, display `\[ ... \]`. Anchors: lowercase,
hyphenated, unique, stable (they are linked from the slides).

## A demo

`book/demos/<NN_name>/<demo>.js`:

```js
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, select, checkbox, rng, la, fmt, alpha } = PR;
  const ui = layout(el, { title: '...', caption: '... what the colours mean, what the user can do ...' });
  const plot = new Plot(ui.stage, { width: 440, height: 340, xlim: [-3, 3], ylim: [-3, 3], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const s = slider(ui.controls, 'λ', { min: 0, max: 5, step: 0.1, value: 1 }, draw);
  function draw() { plot.clear(); /* field / contour / points / lines */ plot.axes(); ui.readout.textContent = '...'; }
  draw();
}
```

Show results as plots, not as text: the result of a demo (an error, a loss, a likelihood, a comparison) belongs in a
plot that updates live -- `PR.bars(...)` for comparisons, `PR.trace(...)` for values over iterations or a parameter,
`plot.tag(x, y, text)` for a number next to its object, `PR.column(ui.stage)` for a column of small plots beside the
main plot. `ui.readout` is for one short line at most. References: `01_introduction/iris-features.js`,
`01_introduction/second-feature.js`, `11_optimization/narrow-valley.js`.

Rules:
- Correct maths first: compute exactly what the slide says (same formulas, same notation, same example numbers where the
  slide has a worked example -- reproduce it, so students can compare). Use `rng(seed)` for reproducible data.
- Interactive, not an animation to watch: drag points (`plot.draggable`), click to add samples (`plot.onClick`), sliders,
  Step/Run/Reset buttons (`PR.animator`). A readout line with the relevant numbers.
- Colours: classes as on the slides -- `C.base` dots for class 1 / +1, `C.orange` squares for class 2 / -1 (use
  `PR.CLASS[k]` for K classes), decision regions with `alpha(color, .15-.25)`, boundaries black, vectors `C.blue`.
- Fast: redraw < 50 ms (use `plot.field(f, 4-6)` resolution; precompute where possible). No external libraries, no network.
- Sizes: plots 300-460 px wide; two plots side by side fit (`ui.stage` wraps).
- Keep each demo self-contained, 40-200 lines, with a header comment naming the slides it belongs to.

## Linking the slides to the demos

For every demo, add ONE line `\demolink{<NN_name>}{<anchor>}` inside the matching frame of `<NN_name>.tex`, directly after
the `\frametitle{...}` line (or as the first line of the frame body for frames with the title in the `\begin{frame}`
arguments, e.g. Geek Breaks). It prints a small "▶ Interactive demo" link in the slide corner; it does not change the
layout. One link per frame; pick the slide where the concept is introduced. Do not touch the `%>` note lines or anything
else in the .tex file.

## Check (mandatory)

    PATH="$PWD/build/venv/bin:$PATH" mkdocs build --strict -d build/site-<NN_name> 2>&1 | grep -iE "warn|error" || echo clean   # own output dir: other authors build at the same time
    node --check book/demos/<NN_name>/*.js          # syntax
    node book/check_demos.mjs <NN_name>             # mounts every demo of the chapter in a fake DOM, reports exceptions
    ./scripts/build_chapters.sh <NN_name>           # slides still build (0 errors), then grep '^! ' build/pr-<NN_name>.log

`book/check_demos.mjs` runs each demo's `mount` and its draw path with a stub canvas: it catches exceptions and NaN
coordinates but cannot judge how the demo looks -- keep the plots simple and the logic correct.

## Report back (short)

List of sections/anchors with their demos, which slides got a `\demolink`, anything you could not cover and why, and any
slide error you noticed (do not fix slides).
