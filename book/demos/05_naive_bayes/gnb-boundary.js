// Decision boundary of Gaussian naive Bayes (slides "Naive Bayes" (logit transform, generalized additive model) and
// "Naive Bayes (cont.)": quadratic without mixed terms, linear if the variances are equal per feature).
// Default values are the example of the slide: sigma_0 = (0.5, 0.7), sigma_1 = (1.0, 0.7) -> parabola.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Gaussian naive Bayes: one 1-D function per feature',
    caption: 'Blue dots: class y = 0, orange: class y = 1 (equal priors); ellipses: 1σ (solid) and 2σ (dashed) of the ' +
      'axis-aligned class models. Black: the decision boundary α₀ + Σᵢ α₀,ᵢ(xᵢ) = 0. Drag the two class means.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 360, xlim: [-3, 3.4], ylim: [-2.6, 2.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  let mu = [[-1, -0.6], [1, 0.6]];
  mu.forEach((_, k) => plot.draggable(() => mu[k], (u, v) => { mu[k] = [u, v]; draw(); }));
  const opt = { min: 0.2, max: 1.6, step: 0.05 };
  const s = [
    [slider(ui.controls, 'σ₀,₁', { ...opt, value: 0.5 }, draw), slider(ui.controls, 'σ₀,₂', { ...opt, value: 0.7 }, draw)],
    [slider(ui.controls, 'σ₁,₁', { ...opt, value: 1.0 }, draw), slider(ui.controls, 'σ₁,₂', { ...opt, value: 0.7 }, draw)],
  ];
  const logN1 = (x, m, sd) => -0.5 * ((x - m) / sd) ** 2 - Math.log(sd) - 0.5 * Math.log(2 * Math.PI);
  function draw() {
    const sd = s.map((r) => r.map((q) => q.get()));
    // log-odds log p(y=0|x)/p(y=1|x) = sum_i alpha_{0,i}(x_i) (alpha_0 = 0 for equal priors)
    const g = (x, y) => logN1(x, mu[0][0], sd[0][0]) + logN1(y, mu[0][1], sd[0][1]) - logN1(x, mu[1][0], sd[1][0]) - logN1(y, mu[1][1], sd[1][1]);
    plot.clear();
    plot.field((x, y) => alpha(g(x, y) > 0 ? C.base : C.orange, 0.18), 5);
    plot.axes({ grid: false });
    plot.contour(g, 0, { color: C.black, width: 2.5 });
    [0, 1].forEach((k) => {
      const S = [[sd[k][0] ** 2, 0], [0, sd[k][1] ** 2]], col = PR.CLASS[k];
      plot.ellipse(mu[k], S, 1, { color: col, width: 2 });
      plot.ellipse(mu[k], S, 2, { color: col, width: 1.2, dash: [5, 4] });
      plot.point(mu[k][0], mu[k][1], { color: col, shape: k ? 's' : 'o', label: `μ${k ? '₁' : '₀'}` });
    });
    // coefficients a_i, b_i of alpha_{0,i}(x_i) = a_i x_i^2 + b_i x_i + c_i
    const coef = [0, 1].map((i) => {
      const v0 = sd[0][i] ** 2, v1 = sd[1][i] ** 2;
      return { a: 1 / (2 * v1) - 1 / (2 * v0), b: mu[0][i] / v0 - mu[1][i] / v1 };
    });
    const quad = coef.filter((c) => Math.abs(c.a) > 1e-9).length;
    const kind = quad === 0 ? 'linear (equal variances in both features)' : quad === 1 ? 'quadratic in one feature only (a parabola)' : 'quadratic, axis-aligned (no x₁x₂ term)';
    ui.readout.textContent = `a₁ = ${fmt(coef[0].a)}, b₁ = ${fmt(coef[0].b)};  a₂ = ${fmt(coef[1].a)}, b₂ = ${fmt(coef[1].b)}  --  boundary: ${kind}`;
  }
  draw();
}
