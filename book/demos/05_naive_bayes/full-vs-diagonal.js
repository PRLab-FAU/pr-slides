// Full vs. diagonal covariance (slides "An Example: Naive Bayes and Gaussians (cont.)": quadratic decision boundary
// that considers statistical dependency vs. the one assuming independence of x_1 and x_2).
// Both models are estimated (ML) from the same training sample; the test error uses 2 x 2000 fresh samples.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, la, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Gaussian classifier with full vs. diagonal covariance matrices',
    caption: 'Blue dots: class 0, orange squares: class 1 (equal priors). Ellipses: 1σ contours of the estimated class ' +
      'models. Left: full covariance matrices (5 parameters per class), right: naive Bayes, diagonal matrices (4 per ' +
      'class). Gray dashed: the boundary of the true densities.',
  });
  const opts = { width: 330, height: 320, xlim: [-3.5, 3.5], ylim: [-3.2, 3.2], equal: true, xlabel: 'x₁', ylabel: 'x₂' };
  const L = new Plot(ui.stage, opts), R = new Plot(ui.stage, opts);
  const rho = slider(ui.controls, 'correlation ρ of class 1', { min: -0.95, max: 0.95, step: 0.05, value: 0.85 }, () => { truth(); sample(); fit(); draw(); });
  const m = slider(ui.controls, 'samples per class m', { min: 3, max: 200, step: 1, value: 30 }, () => { sample(); fit(); draw(); });
  let seed = 7;
  button(ui.controls, 'New training sample', () => { seed++; sample(); fit(); draw(); });

  const MU = [[0.9, 0.9], [-0.9, -0.7]];
  let S = [], data = [], test = [], full = [], diag = [];
  function logN(x, mu, Sg) {
    const d = [x[0] - mu[0], x[1] - mu[1]], det = la.det2(Sg);
    const q = (Sg[1][1] * d[0] * d[0] - 2 * Sg[0][1] * d[0] * d[1] + Sg[0][0] * d[1] * d[1]) / det;
    return -0.5 * q - 0.5 * Math.log(det) - Math.log(2 * Math.PI);
  }
  function truth() {
    const r = rho.get(), a = 1.1, b = 0.55;
    S = [[[1.0, 0], [0, 0.8]], [[a * a, r * a * b], [r * a * b, b * b]]];
  }
  function draws(gen, n, Sg, mu) { const out = []; for (let i = 0; i < n; i++) out.push(gen.gauss2(mu, Sg)); return out; }
  function sample() {
    const g = rng(seed);
    data = [0, 1].map((k) => draws(g, m.get(), S[k], MU[k]));
    const gt = rng(999);
    test = [0, 1].map((k) => draws(gt, 2000, S[k], MU[k]));
  }
  function fit() {
    full = data.map((X) => { const mu = la.mean(X), Sg = la.cov(X, mu); Sg[0][0] += 1e-6; Sg[1][1] += 1e-6; return { mu, S: Sg }; });
    diag = full.map(({ mu, S: Sg }) => ({ mu, S: [[Sg[0][0], 0], [0, Sg[1][1]]] }));
  }
  const g = (model) => (x, y) => logN([x, y], model[0].mu, model[0].S) - logN([x, y], model[1].mu, model[1].S);
  function err(model) {
    const f = g(model); let e = 0;
    test[0].forEach((p) => { if (f(p[0], p[1]) < 0) e++; });
    test[1].forEach((p) => { if (f(p[0], p[1]) >= 0) e++; });
    return e / 4000;
  }
  function panel(P, model, title) {
    const f = g(model);
    P.clear();
    P.field((x, y) => alpha(f(x, y) > 0 ? C.base : C.orange, 0.16), 5);
    P.axes({ grid: false });
    P.contour((x, y) => logN([x, y], MU[0], S[0]) - logN([x, y], MU[1], S[1]), 0, { color: C.gray, width: 1.5, dash: [5, 4], n: 80 });
    P.contour(f, 0, { color: C.black, width: 2.5, n: 100 });
    data.forEach((X, k) => X.forEach((p) => P.point(p[0], p[1], { color: PR.CLASS[k], shape: k ? 's' : 'o', r: 3.5 })));
    model.forEach((c, k) => P.ellipse(c.mu, c.S, 1, { color: k ? '#a64d0f' : C.blue, width: 2 }));
    P.text(P.xlim[0] + 0.1, P.ylim[1] - 0.25, title, { size: 12 });
  }
  function draw() {
    panel(L, full, 'full covariance'); panel(R, diag, 'naive Bayes (diagonal)');
    ui.readout.textContent = `test error: full ${fmt(100 * err(full), 3)} %,  naive Bayes ${fmt(100 * err(diag), 3)} %  ` +
      `(m = ${m.get()} per class; parameters per class: 5 vs. 4)`;
  }
  truth(); sample(); fit(); draw();
}
