// Maximize f0(p) = sum_k a_k log p_k subject to sum_k p_k = 1 (Lagrange multiplier), K = 2
// (slides: "Constrained Optimization" and its continuations).
// Solution p_k = a_k / sum_l a_l; at the optimum grad f0 = (a1/p1, a2/p2) is parallel to (1, 1), nu = -sum a_k.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt } = PR;
  const ui = layout(el, {
    title: 'Constrained maximization: Σ a_k log p_k with Σ p_k = 1',
    caption: 'Gray: level curves of f₀(p₁, p₂) = a₁ log p₁ + a₂ log p₂; orange: the level curve through the optimum. ' +
      'Blue line: the constraint p₁ + p₂ = 1. Drag the red point along the constraint: the arrow is ∇f₀ = (a₁/p₁, a₂/p₂). ' +
      'Only at the optimum it is perpendicular to the line -- the Lagrange condition a_k/p_k + ν = 0.',
  });
  const plot = new Plot(ui.stage, { width: 400, height: 380, xlim: [0, 1.1], ylim: [0, 1.1], equal: true, xlabel: 'p₁', ylabel: 'p₂' });
  const s1 = slider(ui.controls, 'a₁', { min: 0.1, max: 5, step: 0.1, value: 2 }, draw);
  const s2 = slider(ui.controls, 'a₂', { min: 0.1, max: 5, step: 0.1, value: 1 }, draw);
  let t = 0.4;                                             // current point (t, 1 - t) on the constraint
  plot.draggable(() => [t, 1 - t], (x, y) => { t = Math.min(0.98, Math.max(0.02, (x - y + 1) / 2)); });
  plot.onDrag(draw);
  function draw() {
    const a1 = s1.get(), a2 = s2.get(), f = (x, y) => (x > 0 && y > 0 ? a1 * Math.log(x) + a2 * Math.log(y) : -60);
    const ph = [a1 / (a1 + a2), a2 / (a1 + a2)], fopt = f(ph[0], ph[1]);
    plot.clear(); plot.axes();
    for (const d of [0.6, 1.4, 2.4, 3.6, 5]) plot.contour(f, fopt - d, { color: '#bbbbbb', width: 1, n: 90 });
    plot.contour(f, fopt, { color: C.orange, width: 2.5, n: 120 });
    plot.line([[0, 1], [1, 0]], { color: C.blue, width: 2.5 });
    const p = [t, 1 - t], g = [a1 / p[0], a2 / p[1]], gn = Math.hypot(...g);
    plot.arrow(p, [p[0] + 0.3 * g[0] / gn, p[1] + 0.3 * g[1] / gn], { color: C.red, width: 2, label: '∇f₀' });
    plot.point(ph[0], ph[1], { color: C.orange, shape: 'x', r: 7, label: 'p̂' });
    plot.point(p[0], p[1], { color: C.red, r: 6 });
    const cosang = (g[0] - g[1]) / (Math.SQRT2 * gn);      // component along the line direction (1, -1)/sqrt 2
    ui.readout.textContent = `p = (${fmt(p[0])}, ${fmt(p[1])}): f₀ = ${fmt(f(p[0], p[1]), 4)},  ∇f₀ = (${fmt(g[0])}, ${fmt(g[1])}), ` +
      `slope along the constraint ${fmt(cosang * gn, 3)};  optimum p̂ = a/Σa = (${fmt(ph[0])}, ${fmt(ph[1])}), ν = −Σa = ${fmt(-(a1 + a2))}, f₀(p̂) = ${fmt(fopt, 4)}`;
  }
  draw();
}
