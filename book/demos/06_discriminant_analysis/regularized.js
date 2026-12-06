// Regularized covariance matrices (slide "Gaussian Classifier (cont.)": from linear to quadratic decision
// boundaries): Sigma_y(alpha) = alpha Sigma_y + (1 - alpha) Sigma with the joint Sigma = (Sigma_1 + Sigma_2)/2.
// Class models of the slide: Sigma_1 = 0.592^2 I, Sigma_2 = R(31.7 deg) diag(1.426^2, 0.684^2) R^T, equal priors.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, la, fmt, alpha, rng, trace, column } = PR;
  const ui = layout(el, {
    title: 'From linear (α = 0) to quadratic (α = 1) decision boundaries',
    caption: 'Blue: class 1, orange: class 2; solid ellipses: 1σ contours of Σ_y(α) used by the classifier, thin dotted: ' +
      'of the class-wise Σ_y. Black: the boundary for the current α; gray: α = 0, 0.3, 0.7, 1 as on the slide. ' +
      'Drag the class means. Right: error rate of the classifier for every α on 2 × 1000 samples drawn from the class-wise ' +
      'models Σ₁, Σ₂ (dashed line: current α).',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 340, xlim: [-3, 3.6], ylim: [-2.4, 2.4], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const et = trace(column(ui.stage), { width: 300, height: 220, xlabel: 'α', ylabel: 'error (%)' });
  const gz = rng(31), Z = Array.from({ length: 2000 }, () => [gz.normal(), gz.normal()]);
  const AL = Array.from({ length: 21 }, (_, i) => i / 20);
  let curve = null;                      // error vs. α, recomputed when a mean moves
  const a = slider(ui.controls, 'α', { min: 0, max: 1, step: 0.01, value: 0.5 }, draw);
  const ref = checkbox(ui.controls, 'show α = 0, .3, .7, 1', true, draw);
  let mu = [[-1, 0], [1.3, 0.2]];
  mu.forEach((_, k) => plot.draggable(() => mu[k], (u, v) => { mu[k] = [u, v]; curve = null; draw(); }));
  const t = 31.7 * Math.PI / 180, c = Math.cos(t), s = Math.sin(t), l1 = 1.426 ** 2, l2 = 0.684 ** 2;
  const S1 = [[0.592 ** 2, 0], [0, 0.592 ** 2]];
  const S2 = [[c * c * l1 + s * s * l2, c * s * (l1 - l2)], [c * s * (l1 - l2), s * s * l1 + c * c * l2]];
  const SJ = [[0, 1].map((j) => (S1[0][j] + S2[0][j]) / 2), [0, 1].map((j) => (S1[1][j] + S2[1][j]) / 2)];
  const mix = (A, al) => A.map((row, i) => row.map((v, j) => al * v + (1 - al) * SJ[i][j]));
  function logN(x, y, m, S) {
    const det = la.det2(S), u = x - m[0], v = y - m[1];
    return -0.5 * (S[1][1] * u * u - 2 * S[0][1] * u * v + S[0][0] * v * v) / det - 0.5 * Math.log(det);
  }
  const g = (al) => { const A = mix(S1, al), B = mix(S2, al); return (x, y) => logN(x, y, mu[0], A) - logN(x, y, mu[1], B); };
  // samples of the true class models: x = mu_y + L_y z with the Cholesky factor L_y of Sigma_y
  const chol = (S) => { const l11 = Math.sqrt(S[0][0]), l21 = S[1][0] / l11; return [[l11, 0], [l21, Math.sqrt(S[1][1] - l21 * l21)]]; };
  const LC = [chol(S1), chol(S2)];
  function errorRate(al) {
    const f = g(al); let e = 0;
    Z.forEach(([z1, z2], i) => {
      const k = i < 1000 ? 0 : 1, L = LC[k], x = mu[k][0] + L[0][0] * z1, y = mu[k][1] + L[1][0] * z1 + L[1][1] * z2;
      if ((f(x, y) > 0 ? 0 : 1) !== k) e++;
    });
    return 100 * e / Z.length;
  }
  function draw() {
    const al = a.get(), f = g(al);
    plot.clear();
    plot.field((x, y) => alpha(f(x, y) > 0 ? C.base : C.orange, 0.15), 5);
    plot.axes({ grid: false });
    if (ref.get()) for (const r of [0, 0.3, 0.7, 1]) plot.contour(g(r), 0, { color: C.gray, width: 1.2, dash: r === 0 ? [6, 4] : null, n: 80 });
    plot.contour(f, 0, { color: C.black, width: 2.5, n: 100 });
    [[S1, 0], [S2, 1]].forEach(([S, k]) => {
      plot.ellipse(mu[k], S, 1, { color: PR.CLASS[k], width: 1, dash: [2, 3] });
      plot.ellipse(mu[k], mix(S, al), 1, { color: PR.CLASS[k], width: 2.5 });
      plot.point(mu[k][0], mu[k][1], { color: PR.CLASS[k], shape: k ? 's' : 'o', label: `Σ${k ? '₂' : '₁'}(α)` });
    });
    plot.tag(plot.xlim[1], plot.ylim[0], `α = ${fmt(al)}: boundary ${al === 0 ? 'linear (shared Σ)' : 'quadratic'}`, { align: 'right', baseline: 'bottom', size: 12 });
    if (!curve) curve = AL.map((r) => [r, errorRate(r)]);
    const ea = errorRate(al);
    const top = Math.max(...curve.map((c) => c[1]));
    et.update([{ points: curve, color: C.black }], { mark: al, xlim: [0, 1], ylim: [0, Math.max(1, top * 1.35)] });
    et.plot.point(al, ea, { color: C.red, r: 4.5 });
    et.plot.tag(1, et.plot.ylim[1], `α = ${fmt(al)}: ${fmt(ea, 3)} %`, { align: 'right', baseline: 'top', color: C.red });
    ui.readout.textContent = '';
  }
  draw();
}
