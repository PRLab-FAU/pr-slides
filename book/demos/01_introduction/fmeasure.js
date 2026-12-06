// Why not average? (Geek Break "Why not average? (1/3)-(3/3)"): recall r and precision p combined by the arithmetic,
// geometric and harmonic mean F = 2rp/(r + p). Lines of constant F hug the axes, lines of constant (r + p)/2 do not.
export function mount(el, PR) {
  const { C, Plot, layout, button, legend, fmt, column, bars } = PR;
  const ui = layout(el, {
    title: 'F-measure: the harmonic mean as a soft minimum',
    caption: 'Drag the black classifier point in the recall-precision plane. Blue curves: constant F (0.2, 0.5, 0.8); ' +
      'dashed gray lines: constant arithmetic mean; orange curve: the F-level of your point. Orange dot: "everyone is ill" ' +
      '(r = 1, p = 0.01), blue dot: classifier B of the worked example (r = 0.8, p = 8/58). Right: the means of r and p for ' +
      'your point, always ordered min ≤ harmonic (F) ≤ geometric ≤ arithmetic ≤ max.',
  });
  const left = column(ui.stage), right = column(ui.stage);
  const plot = new Plot(left, { width: 380, height: 380, xlim: [0, 1], ylim: [0, 1], equal: true, xlabel: 'recall r', ylabel: 'precision p' });
  const mb = bars(right, { width: 320, height: 230, ylabel: 'mean of r and p', ymax: 1.15, format: (v) => fmt(v, 2) });
  legend(left, [[C.base, 'constant F', '-'], [C.gray, 'constant (r + p)/2', '-'], [C.orange, 'F of your point', '-']]);
  let x = [0.6, 0.5];
  plot.draggable(() => x, (u, v) => { x = [Math.max(u, 0.001), Math.max(v, 0.001)]; draw(); });
  button(ui.controls, 'Move to "everyone is ill"', () => { x = [1, 0.01]; draw(); });
  button(ui.controls, 'Move to classifier B', () => { x = [0.8, 8 / 58]; draw(); });
  const F = (r, p) => (r + p > 0 ? 2 * r * p / (r + p) : 0);
  function draw() {
    plot.clear().axes();
    for (const a of [0.2, 0.5, 0.8]) {
      plot.line([[0, 2 * a], [2 * a, 0]].map(([u, v]) => (u > 1 ? [1, v + u - 1] : v > 1 ? [u + v - 1, 1] : [u, v])), { color: C.gray, width: 1.5, dash: [5, 4] });
      plot.fn((r) => (2 * r - a > 0 ? a * r / (2 * r - a) : NaN), { color: C.base, width: 2, domain: [a / (2 - a), 1] });
      plot.text(0.97, a * 0.97 / (1.94 - a) + 0.03, 'F=' + a, { color: C.base, size: 11, align: 'right' });
    }
    const f = F(...x);
    if (f > 0.01) plot.fn((r) => (2 * r - f > 0 ? f * r / (2 * r - f) : NaN), { color: C.orange, width: 2, domain: [f / (2 - f), 1] });
    plot.point(1, 0.01, { color: C.orange, r: 5 });
    plot.point(0.8, 8 / 58, { color: C.blue, r: 5, label: 'B' });
    plot.point(x[0], x[1], { color: C.black, r: 6 });
    const [r, p] = x;
    plot.tag(x[0], x[1] + 0.03, `r = ${fmt(r, 2)}, p = ${fmt(p, 2)}`, { align: x[0] > 0.7 ? 'right' : 'left', baseline: 'bottom', size: 11 });
    mb.update([['min', Math.min(r, p), C.gray], ['F', f, C.orange, 'harmonic'], ['geom.', Math.sqrt(r * p), C.light], ['(r+p)/2', (r + p) / 2, C.gray, 'arithm.'], ['max', Math.max(r, p), C.gray]]
      .map(([label, value, color, sub]) => ({ label, value, color, sub, highlight: label === 'F' })));
    ui.readout.textContent = '';
  }
  draw();
}
