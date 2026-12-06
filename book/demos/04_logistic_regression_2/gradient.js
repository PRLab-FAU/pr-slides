// The gradient as a sum of per-sample arrows (slides "Gradient of the Log-Likelihood Function" and "(cont.)"):
// ∂L/∂θ = Σᵢ (yᵢ − g(θᵀxᵢ)) xᵢ. Slide example: θ = (1, 0), six samples, gradient (−0.438, 2.792); a step with η = 0.25
// gives θ ≈ (0.89, 0.70) and all six samples on the correct side.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, checkbox, fmt, alpha, sigmoid, bars, column } = PR;
  const ui = layout(el, {
    title: 'Each sample pulls θ along xᵢ, weighted by its error yᵢ − g(θᵀxᵢ)',
    caption: 'Blue dots: y = 1, orange squares: y = 0 (drag them). Thin arrows: the contributions (yᵢ − gᵢ)xᵢ; green: their ' +
      'sum, the gradient. Dark blue: θ (drag its tip) and the boundary θᵀx = 0 (dashed); dotted: the boundary after one ' +
      'gradient ascent step θ + η·∂L/∂θ. Shaded: the side where g(θᵀx) > ½; red rings: misclassified. Right: the ' +
      'cross-entropy −L(θ) and the number of misclassified samples now and after the step.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 400, xlim: [-2.8, 2.8], ylim: [-2.8, 2.9], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const lossB = bars(col, { width: 300, height: 200, ylabel: '−L(θ)' });
  const errB = bars(col, { width: 300, height: 190, ylabel: 'misclassified', ymax: 7 });
  const SLIDE = [[2, 1, 1], [1.5, -1.5, 1], [-1, 1.5, 1], [-2, -0.5, 0], [-1.5, -1.8, 0], [1, -2, 0]];
  let data = SLIDE.map((p) => [...p]), theta = [1, 0];
  const eta = slider(ui.controls, 'step size η', { min: 0.05, max: 1, step: 0.05, value: 0.25 }, draw);
  const preview = checkbox(ui.controls, 'show the step', true, draw);
  button(ui.controls, 'Take the step', () => { theta = next(); draw(); });
  button(ui.controls, 'Reset (slide example)', () => { data = SLIDE.map((p) => [...p]); theta = [1, 0]; draw(); });
  data.forEach((_, i) => plot.draggable(() => data[i], (x, y) => { data[i][0] = x; data[i][1] = y; draw(); }));
  plot.draggable(() => theta, (x, y) => { theta = [x, y]; draw(); });
  const grad = () => data.reduce((G, [a, b, y]) => { const r = y - sigmoid(theta[0] * a + theta[1] * b); return [G[0] + r * a, G[1] + r * b]; }, [0, 0]);
  const next = () => { const G = grad(); return [theta[0] + eta.get() * G[0], theta[1] + eta.get() * G[1]]; };
  const errors = (t) => data.filter(([a, b, y]) => (t[0] * a + t[1] * b > 0 ? 1 : 0) !== y).length;
  const sp = (z) => Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z)));
  const L = (t) => data.reduce((s, [a, b, y]) => { const z = t[0] * a + t[1] * b; return s - (y ? sp(-z) : sp(z)); }, 0);
  function draw() {
    const G = grad(), t1 = next();
    plot.clear();
    if (theta[0] || theta[1]) plot.field((x, y) => (theta[0] * x + theta[1] * y > 0 ? alpha(C.base, 0.1) : null), 5);
    plot.axes({ origin: true });
    if (theta[0] || theta[1]) plot.hyperplane(theta, 0, { color: C.blue, width: 2, dash: [6, 4] });
    if (preview.get() && (t1[0] || t1[1])) {
      plot.hyperplane(t1, 0, { color: C.blue, width: 2.5, dash: [2, 3] });
      plot.arrow([0, 0], t1, { color: C.light, width: 2, label: 'θ + η∂L/∂θ' });
    }
    for (const [a, b, y] of data) {
      const r = y - sigmoid(theta[0] * a + theta[1] * b), d = [r * a, r * b];
      if (Math.hypot(...d) > 0.04) plot.arrow([a, b], [a + d[0], b + d[1]], { color: y ? C.base : C.orange, width: 2, head: 7 });
      plot.point(a, b, { color: y ? C.base : C.orange, shape: y ? 'o' : 's', ring: (theta[0] * a + theta[1] * b > 0 ? 1 : 0) !== y ? C.red : null });
    }
    if (Math.hypot(...G) > 0.02) plot.arrow([0, 0], G, { color: C.green, width: 3, label: '∂L/∂θ' });
    plot.arrow([0, 0], theta, { color: C.blue, width: 3, label: 'θ' });
    const sub = (t) => `θ = (${fmt(t[0], 2)}, ${fmt(t[1], 2)})`;
    lossB.update([{ label: 'now', sub: sub(theta), value: -L(theta), color: C.blue }, { label: 'after the step', sub: sub(t1), value: -L(t1), color: C.light }]);
    errB.update([{ label: 'now', value: errors(theta), color: C.red }, { label: 'after the step', value: errors(t1), color: C.gray }]);
    ui.readout.textContent = `θ = (${fmt(theta[0])}, ${fmt(theta[1])}),  ∂L/∂θ = (${fmt(G[0])}, ${fmt(G[1])})`;
  }
  draw();
}
