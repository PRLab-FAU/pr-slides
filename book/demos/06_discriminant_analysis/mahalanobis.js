// Euclid or Mahalanobis? (slides "Gaussian Classifier", "The Gaussian Is an Algorithm", "Gaussian Classifier
// (cont.)" and "Euclid or Mahalanobis?"). Shared covariance Sigma = R(30 deg) diag(2^2, 0.5^2) R^T, equal priors,
// mu_0 = (0,0), mu_1 = (2.5,-0.5), x = (2,1.2) as on the slide: Euclid 2.33 / 1.77, Mahalanobis 1.17 / 3.45.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha, bars } = PR;
  const ui = layout(el, {
    title: 'Nearest mean (Euclid) vs. Gaussian classifier (Mahalanobis)',
    caption: 'Left: original space, ellipses = 1σ / 2σ contours of the shared Σ; gray dashed: Euclidean boundary ' +
      '(bisector of the means), black: Mahalanobis boundary; shading = decision of the Gaussian classifier. Right: the ' +
      'same after whitening x′ = D^(−1/2) Uᵀ x -- the ellipses become circles and Mahalanobis becomes Euclid. ' +
      'Drag the means and the star x (in either plot). Bottom: Euclidean and Mahalanobis distances of x to both means; ' +
      'the nearer mean (highlighted) is the decision of each rule. Below each Mahalanobis bar: −log p(x|y).',
  });
  const L = new Plot(ui.stage, { width: 360, height: 300, xlim: [-2.6, 4.6], ylim: [-2.6, 2.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const R = new Plot(ui.stage, { width: 300, height: 300, xlim: [-4.5, 4.5], ylim: [-4.5, 4.5], equal: true, xlabel: "x′₁", ylabel: "x′₂" });
  const db = bars(ui.stage, { width: 470, height: 190, ylabel: 'distance of x to the mean' });
  const th = slider(ui.controls, 'angle of Σ', { min: 0, max: 180, step: 1, value: 30, format: (v) => v + '°' }, draw);
  const sa = slider(ui.controls, 'σ long', { min: 0.3, max: 3, step: 0.05, value: 2 }, draw);
  const sb = slider(ui.controls, 'σ short', { min: 0.2, max: 2, step: 0.05, value: 0.5 }, draw);
  let mu = [[0, 0], [2.5, -0.5]], x = [2, 1.2];
  let U, dv;                                   // U columns u1, u2; dv = (d_1, d_2) variances
  const phi = (p) => [(U[0][0] * p[0] + U[1][0] * p[1]) / Math.sqrt(dv[0]), (U[0][1] * p[0] + U[1][1] * p[1]) / Math.sqrt(dv[1])];
  const phiInv = (q) => { const a = q[0] * Math.sqrt(dv[0]), b = q[1] * Math.sqrt(dv[1]); return [U[0][0] * a + U[0][1] * b, U[1][0] * a + U[1][1] * b]; };
  mu.forEach((_, k) => L.draggable(() => mu[k], (u, v) => { mu[k] = [u, v]; draw(); }));
  L.draggable(() => x, (u, v) => { x = [u, v]; draw(); });
  R.draggable(() => phi(x), (u, v) => { x = phiInv([u, v]); draw(); });
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  function star(P, p) { P.point(p[0], p[1], { color: C.black, shape: 'x', r: 6, label: 'x' }); }
  function draw() {
    const t = th.get() * Math.PI / 180;
    U = [[Math.cos(t), -Math.sin(t)], [Math.sin(t), Math.cos(t)]]; dv = [sa.get() ** 2, sb.get() ** 2];
    const S = [0, 1].map((i) => [0, 1].map((j) => U[i][0] * U[j][0] * dv[0] + U[i][1] * U[j][1] * dv[1]));
    const m2 = (p, k) => { const a = phi(p), b = phi(mu[k]); return dist(a, b); };      // Mahalanobis distance
    const gM = (u, v) => m2([u, v], 0) ** 2 - m2([u, v], 1) ** 2;                       // > 0: class 1
    const w = [mu[1][0] - mu[0][0], mu[1][1] - mu[0][1]], b = -(mu[1][0] ** 2 + mu[1][1] ** 2 - mu[0][0] ** 2 - mu[0][1] ** 2) / 2;
    // left: original space
    L.clear();
    L.field((u, v) => alpha(gM(u, v) > 0 ? C.orange : C.base, 0.14), 5);
    L.axes({ grid: false });
    [0, 1].forEach((k) => { L.ellipse(mu[k], S, 1, { color: PR.CLASS[k], width: 2 }); L.ellipse(mu[k], S, 2, { color: PR.CLASS[k], width: 1, dash: [5, 4] }); });
    L.hyperplane(w, b, { color: C.gray, width: 2, dash: [6, 4] });
    L.contour(gM, 0, { color: C.black, width: 2.5, n: 60 });
    [0, 1].forEach((k) => { L.line([mu[k], x], { color: PR.CLASS[k], width: 1.5, dash: [3, 3] }); L.point(mu[k][0], mu[k][1], { color: PR.CLASS[k], shape: k ? 's' : 'o', label: k ? 'μ₁' : 'μ₀' }); });
    star(L, x);
    // right: whitened space
    const xw = phi(x), mw = mu.map(phi), Uw = [w[0] * U[0][0] + w[1] * U[1][0], w[0] * U[0][1] + w[1] * U[1][1]];
    R.clear();
    R.field((u, v) => alpha(dist([u, v], mw[0]) > dist([u, v], mw[1]) ? C.orange : C.base, 0.14), 5);
    R.axes({ grid: false });
    [0, 1].forEach((k) => { R.ellipse(mw[k], [[1, 0], [0, 1]], 1, { color: PR.CLASS[k], width: 2 }); R.ellipse(mw[k], [[1, 0], [0, 1]], 2, { color: PR.CLASS[k], width: 1, dash: [5, 4] }); });
    R.hyperplane([Uw[0] * Math.sqrt(dv[0]), Uw[1] * Math.sqrt(dv[1])], b, { color: C.gray, width: 2, dash: [6, 4] });
    R.hyperplane([mw[1][0] - mw[0][0], mw[1][1] - mw[0][1]], -(mw[1][0] ** 2 + mw[1][1] ** 2 - mw[0][0] ** 2 - mw[0][1] ** 2) / 2, { color: C.black, width: 2.5 });
    [0, 1].forEach((k) => { R.line([mw[k], xw], { color: PR.CLASS[k], width: 1.5, dash: [3, 3] }); R.point(mw[k][0], mw[k][1], { color: PR.CLASS[k], shape: k ? 's' : 'o', label: k ? "μ′₁" : "μ′₀" }); });
    star(R, xw);
    const e = [dist(x, mu[0]), dist(x, mu[1])], m = [m2(x, 0), m2(x, 1)];
    const nll = m.map((d) => 0.5 * d * d + 0.5 * Math.log(4 * Math.PI * Math.PI * dv[0] * dv[1]));
    const ew = e[0] <= e[1] ? 0 : 1, mw2 = m[0] <= m[1] ? 0 : 1;
    db.update([
      { label: 'Euclid, μ₀', value: e[0], color: ew === 0 ? C.base : C.light, highlight: ew === 0 },
      { label: 'Euclid, μ₁', value: e[1], color: ew === 1 ? C.orange : '#f3b07c', highlight: ew === 1 },
      { label: 'Mahalanobis, μ₀', value: m[0], color: mw2 === 0 ? C.base : C.light, highlight: mw2 === 0, sub: `−log p = ${fmt(nll[0])}` },
      { label: 'Mahalanobis, μ₁', value: m[1], color: mw2 === 1 ? C.orange : '#f3b07c', highlight: mw2 === 1, sub: `−log p = ${fmt(nll[1])}` },
    ]);
    db.plot.line([[2, 0], [2, db.plot.ylim[1]]], { color: C.lightgray, width: 1 });
    ui.readout.textContent = `nearest mean says class ${ew}, Gaussian classifier says class ${mw2}`;
  }
  draw();
}
