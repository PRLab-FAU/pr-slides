// Lagrange multipliers (slide "Excursus: Optimization with Constraints") and the Geek Break
// "Is λ a Lagrange multiplier or a regularization weight?".
// Left: maximize f(x, y) = x + y on the circle x² + y² = 1. Right: min x² + λ(x - 1)² versus the constraint x = 1.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha, linspace } = PR;
  const ui = layout(el, {
    title: 'Lagrange multiplier versus penalty weight',
    caption: 'Left: gray lines are level lines of f = x + y, the orange circle is the constraint. Drag the point along the circle. ' +
      'Green: ∇f, blue: the circle normal ∇g = 2(x, y). At the maximum both are parallel: ∇f + 2λ(x, y) = 0. ' +
      'Right: the penalty x² + λ(x − 1)² for the chosen λ; its minimum x* = λ/(1 + λ) reaches the constraint x = 1 (orange) only for λ → ∞.',
  });
  const L = new Plot(ui.stage, { width: 330, height: 330, xlim: [-1.7, 1.7], ylim: [-1.7, 1.7], equal: true, xlabel: 'x', ylabel: 'y' });
  const R = new Plot(ui.stage, { width: 330, height: 330, xlim: [-0.5, 1.6], ylim: [-0.1, 2], xlabel: 'x', ylabel: 'x² + λ(x−1)²' });
  let th = -2.2;
  L.draggable(() => [Math.cos(th), Math.sin(th)], (x, y) => { th = Math.atan2(y, x); draw(); });
  button(ui.controls, 'Jump to the maximum', () => { th = Math.PI / 4; draw(); });
  const lam = slider(ui.controls, 'penalty weight λ', { min: 0, max: 30, step: 0.1, value: 1 }, draw);
  function draw() {
    L.clear(); L.axes({ origin: true, grid: false });
    for (const c of linspace(-2, 2, 9)) L.contour((x, y) => x + y, c, { color: alpha(C.gray, .6), width: 1, n: 40 });
    L.ellipse([0, 0], [[1, 0], [0, 1]], 1, { color: C.orange, width: 2, dash: [5, 4] });
    const p = [Math.cos(th), Math.sin(th)], f = p[0] + p[1];
    L.arrow(p, [p[0] + 0.45, p[1] + 0.45], { color: C.green, label: '∇f' });
    L.arrow(p, [p[0] + 0.6 * p[0], p[1] + 0.6 * p[1]], { color: C.blue, label: '∇g' });
    L.point(Math.SQRT1_2, Math.SQRT1_2, { shape: 'ring', color: C.gray, r: 7 });
    L.point(p[0], p[1], { color: C.red, label: `f = ${fmt(f)}` });
    // angle between ∇f = (1,1) and the normal (x, y)
    const cosang = (p[0] + p[1]) / Math.SQRT2, parallel = Math.abs(Math.abs(cosang) - 1) < 1e-3;
    const lagr = parallel ? -1 / (2 * p[0]) : NaN;
    const l = lam.get(), xs = l / (1 + l);
    R.clear(); R.axes();
    R.line([[1, -0.1], [1, 2]], { color: C.orange, width: 2, dash: [6, 4] });
    R.fn((x) => x * x, { color: C.lightgray, width: 2 });
    R.fn((x) => x * x + l * (x - 1) ** 2, { color: C.blue, width: 2.5 });
    R.point(xs, xs * xs + l * (xs - 1) ** 2, { color: C.orange, label: `x* = ${fmt(xs)}` });
    ui.readout.textContent = `circle point (${fmt(p[0])}, ${fmt(p[1])}): f = ${fmt(f)}, angle ∇f vs. normal = ${fmt(Math.acos(Math.max(-1, Math.min(1, cosang))) * 180 / Math.PI)}°` +
      (parallel ? `  →  stationary point, λ = ${fmt(lagr)}` : '') +
      `   |   penalty: x* = λ/(1+λ) = ${fmt(xs)}, constraint violated by ${fmt(1 - xs)}`;
  }
  draw();
}
