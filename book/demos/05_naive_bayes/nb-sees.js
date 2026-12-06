// What naive Bayes sees (slide "What Naive Bayes Sees"): a correlated 2-D Gaussian class (tilted ellipses) and its
// naive-Bayes model, the product of the two marginals (axis-aligned ellipses). Drag the two test points and compare
// the true and the naive densities.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha, la, bars, column } = PR;
  const ui = layout(el, {
    title: 'True class density vs. product of its marginals',
    caption: 'Blue solid: 1σ / 2σ contours of the true class density N(0, Σ) with σ₁ = σ₂ = 1 and correlation ρ. ' +
      'Orange dashed: what naive Bayes models, p(x₁|y) p(x₂|y). Gray curves: the marginals, identical for both models. ' +
      'Drag the two black test points. Right: the densities at A and B under both models, and their ratio A/B.',
  });
  const plot = new Plot(ui.stage, { width: 400, height: 380, xlim: [-3.2, 3.2], ylim: [-3.2, 3.2], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const db = bars(col, { width: 300, height: 190, ylabel: 'density at the point' });
  const rb = bars(col, { width: 300, height: 180, ylabel: 'ratio A/B' });
  const rho = slider(ui.controls, 'correlation ρ', { min: -0.95, max: 0.95, step: 0.05, value: 0.8 }, draw);
  const s2 = slider(ui.controls, 'σ₂', { min: 0.4, max: 1.6, step: 0.05, value: 1 }, draw);
  let P = [[1, 1], [1, -1]];
  P.forEach((_, i) => plot.draggable(() => P[i], (u, v) => { P[i] = [u, v]; draw(); }));

  // log density of N(0, S) at x (2-D)
  function logN(x, S) {
    const det = la.det2(S), Si = [[S[1][1] / det, -S[0][1] / det], [-S[1][0] / det, S[0][0] / det]];
    return -0.5 * la.dot(x, la.matvec(Si, x)) - Math.log(2 * Math.PI) - 0.5 * Math.log(det);
  }
  function draw() {
    const r = rho.get(), b = s2.get();
    const S = [[1, r * b], [r * b, b * b]], D = [[1, 0], [0, b * b]];
    plot.clear();
    plot.field((x, y) => alpha(C.base, 0.35 * Math.exp(logN([x, y], S) - logN([0, 0], S))), 6);
    plot.axes({ origin: true, grid: false });
    // marginals N(0,1) along x1 and N(0, b^2) along x2 (scaled for display)
    const [x0] = plot.xlim, [y0] = plot.ylim;
    plot.fn((x) => y0 + 1.0 * Math.exp(-x * x / 2), { color: C.gray, width: 1.5 });
    plot.line(PR.linspace(y0, -y0, 200).map((y) => [x0 + 1.0 * Math.exp(-y * y / (2 * b * b)), y]), { color: C.gray, width: 1.5 });
    for (const k of [1, 2]) {
      plot.ellipse([0, 0], S, k, { color: C.base, width: k === 1 ? 2.5 : 1.5 });
      plot.ellipse([0, 0], D, k, { color: C.orange, width: k === 1 ? 2.5 : 1.5, dash: [6, 4] });
    }
    const names = ['A', 'B'];
    P.forEach((p, i) => plot.point(p[0], p[1], { color: C.black, r: 4, label: `${names[i]} (${fmt(p[0], 2)}, ${fmt(p[1], 2)})` }));
    const t = P.map((p) => Math.exp(logN(p, S))), n = P.map((p) => Math.exp(logN(p, D)));
    db.update([
      { label: 'A, true', value: t[0], color: C.base }, { label: 'B, true', value: t[1], color: C.base },
      { label: 'A, naive', value: n[0], color: C.orange }, { label: 'B, naive', value: n[1], color: C.orange },
    ]);
    rb.update([
      { label: 'true', value: t[0] / t[1], color: C.base, sub: 'p(A) / p(B)' },
      { label: 'naive Bayes', value: n[0] / n[1], color: C.orange, sub: 'p(A) / p(B)' },
    ]);
    ui.readout.textContent = '';
  }
  draw();
}
