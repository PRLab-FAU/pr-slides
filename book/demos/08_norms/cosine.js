// Inner product, Cauchy–Schwarz and cosine similarity (slides "Inner Product", Geek Breaks "Cauchy–Schwarz (1/3)-(3/3)",
// "Cosine Similarity"). Example of the slide: x = (2, 0.5), y = (1.2, 1.6), cos θ = 0.78.
export function mount(el, PR) {
  const { C, Plot, layout, checkbox, fmt, alpha, column, bars, trace, linspace } = PR;
  const ui = layout(el, {
    title: 'Inner product, angle and cosine similarity',
    caption: 'Drag the tips of x and y. Bold short arrows: the normalized vectors on the dashed unit circle (same angle). ' +
      'Optional: the projection t*y of x onto the line through y; the dashed red height is √q(t*) ≥ 0 -- the whole proof of Cauchy–Schwarz. ' +
      'Right, top: cos θ over the angle θ, the dot marks the current pair. Right, bottom: Cauchy–Schwarz |xᵀy| ≤ ‖x‖₂‖y‖₂ as bars ' +
      '(equal heights = x and y on one line) and the gap q(t*) ≥ 0.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 380, xlim: [-3, 3], ylim: [-2.6, 2.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const tc = trace(col, { width: 300, height: 170, xlabel: 'angle θ (°)', ylabel: 'cos θ' });
  const bc = bars(col, { width: 300, height: 170, ylabel: 'value' });
  const cosCurve = linspace(0, 180, 91).map((t) => [t, Math.cos(t * Math.PI / 180)]);
  let x = [2, 0.5], y = [1.2, 1.6];
  plot.draggable(() => x, (a, b) => { x = [a, b]; draw(); });
  plot.draggable(() => y, (a, b) => { y = [a, b]; draw(); });
  const proj = checkbox(ui.controls, 'show projection (Cauchy–Schwarz)', true, draw);
  function draw() {
    const xy = x[0] * y[0] + x[1] * y[1], nx = Math.hypot(...x), ny = Math.hypot(...y);
    const cos = nx && ny ? xy / (nx * ny) : 0, th = Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI;
    plot.clear(); plot.axes({ origin: true, grid: true });
    plot.ellipse([0, 0], [[1, 0], [0, 1]], 1, { color: C.gray, width: 1, dash: [4, 4] });
    if (proj.get() && ny > 1e-9) {
      const t = xy / (ny * ny), p = [t * y[0], t * y[1]];
      plot.line([[-4 * y[0] / ny, -4 * y[1] / ny], [4 * y[0] / ny, 4 * y[1] / ny]], { color: alpha(C.gray, .5), width: 1 });
      plot.line([x, p], { color: C.red, width: 1.5, dash: [4, 3] });
      plot.point(p[0], p[1], { color: C.red, r: 4, label: 't*y' });
    }
    plot.arrow([0, 0], x, { color: alpha(C.blue, .35), width: 2, label: 'x' });
    plot.arrow([0, 0], y, { color: alpha(C.orange, .45), width: 2, label: 'y' });
    if (nx > 1e-9) plot.arrow([0, 0], [x[0] / nx, x[1] / nx], { color: C.blue, width: 3.5 });
    if (ny > 1e-9) plot.arrow([0, 0], [y[0] / ny, y[1] / ny], { color: C.orange, width: 3.5 });
    const q = ny > 1e-9 ? nx * nx - xy * xy / (ny * ny) : nx * nx;
    plot.tag(-2.9, 2.45, `cos θ = ${fmt(cos, 2)},  θ = ${fmt(th, 3)}°`, { size: 12, baseline: 'top' });
    // cos θ over θ with the current angle
    tc.update([{ points: cosCurve, color: C.base }], { mark: th, xlim: [0, 180], ylim: [-1.15, 1.3] });
    tc.plot.line([[0, 0], [180, 0]], { color: C.gray, width: 1 });
    tc.plot.point(th, cos, { color: C.red, r: 5 });
    tc.plot.tag(176, 1.22, `cos θ = ${fmt(cos, 2)}`, { size: 11, align: 'right', baseline: 'top', color: C.red });
    // Cauchy–Schwarz as bars
    bc.update([
      { label: '|xᵀy|', value: Math.abs(xy), color: C.blue },
      { label: '‖x‖₂‖y‖₂', value: nx * ny, color: C.green },
      { label: 'q(t*)', value: Math.max(q, 0), color: C.red },
    ]);
    ui.readout.textContent = `xᵀy = ${fmt(xy)},  ‖x‖₂ = ${fmt(nx)},  ‖y‖₂ = ${fmt(ny)}`;
  }
  draw();
}
