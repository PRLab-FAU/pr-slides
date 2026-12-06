// Ridge = MAP: the shrinkage path (slides "Ridge Regression (cont.)" statistical approach, "Ridge = MAP: The Shrinkage Path").
// One feature, five samples, no intercept: α_ridge = Σ x_i y_i / (Σ x_i² + λ), λ = σ² / τ².
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha, gaussPdf } = PR;
  const ui = layout(el, {
    title: 'Ridge regression is MAP estimation with a Gaussian prior',
    caption: 'Left: the five samples of the slide, the least-squares line (gray dashed) and the ridge line (blue). Middle: prior N(0, τ²) ' +
      '(green), likelihood (orange) and posterior (blue) of α, each scaled to height 1; the ridge estimate is the posterior mode. ' +
      'Right: the shrinkage path α(λ), λ = σ²/τ² with σ² = 0.5.',
  });
  const xs = [-1.5, -0.5, 0.4, 1.2, 2.0], ys = [-1.2, -0.9, 0.8, 1.0, 2.1], sigma2 = 0.5;
  const sxy = xs.reduce((s, x, i) => s + x * ys[i], 0), sxx = xs.reduce((s, x) => s + x * x, 0);
  const A = new Plot(ui.stage, { width: 250, height: 260, xlim: [-2.5, 2.5], ylim: [-2.5, 2.5], equal: true, xlabel: 'x', ylabel: 'y' });
  const B = new Plot(ui.stage, { width: 250, height: 260, xlim: [-0.5, 1.6], ylim: [0, 1.4], xlabel: 'α' });
  const P = new Plot(ui.stage, { width: 250, height: 260, xlim: [0, 50], ylim: [0, 1.1], xlabel: 'λ', ylabel: 'α̂' });
  const lam = slider(ui.controls, 'λ = σ²/τ²', { min: 0, max: 50, step: 0.1, value: 2 }, draw);
  function draw() {
    const l = lam.get(), a = sxy / (sxx + l), als = sxy / sxx;
    A.clear(); A.axes({ origin: true });
    A.fn((x) => als * x, { color: C.gray, width: 1.5, dash: [5, 4] });
    A.fn((x) => a * x, { color: C.base, width: 2.5 });
    A.tag(A.xlim[0], A.ylim[1], `LS: ${fmt(als)}x`, { baseline: 'top', color: C.gray, size: 10 });
    A.tag(A.xlim[0], A.ylim[1] - 0.45, `ridge: ${fmt(a)}x`, { baseline: 'top', color: C.base, size: 10 });
    xs.forEach((x, i) => A.point(x, ys[i], { color: C.black, r: 4 }));
    // in α: likelihood ∝ N(α; α_LS, σ²/Σx²), prior N(0, τ²), posterior N(α_ridge, σ²/(Σx² + λ))
    B.clear(); B.axes({ xticks: [-0.4, 0, 0.4, 0.8, 1.2, 1.6] });
    const n = (m, v) => (x) => gaussPdf(x, m, Math.sqrt(v)) / gaussPdf(m, m, Math.sqrt(v));
    if (l > 0) B.fn(n(0, sigma2 / l), { color: C.green, width: 2 });
    B.fn(n(als, sigma2 / sxx), { color: C.orange, width: 2 });
    B.fn(n(a, sigma2 / (sxx + l)), { color: C.base, width: 2.5 });
    B.line([[a, 0], [a, 1]], { color: C.base, width: 1, dash: [3, 3] });
    B.tag(1.6, 1.4, `τ² = σ²/λ = ${l > 0 ? fmt(sigma2 / l) : '∞'}`, { align: 'right', baseline: 'top', color: C.green, size: 10 });
    P.clear(); P.axes();
    P.line([[0, als], [50, als]], { color: C.gray, width: 1.5, dash: [5, 4] });
    P.fn((t) => sxy / (sxx + t), { color: C.base, width: 2.5 });
    P.point(l, a, { color: C.red, label: `α̂ = ${fmt(a)}` });
    ui.readout.textContent = `α_ridge = Σxᵢyᵢ / (Σxᵢ² + λ) = ${fmt(sxy)} / (${fmt(sxx)} + ${fmt(l)}) = ${fmt(a)}`;
  }
  draw();
}
