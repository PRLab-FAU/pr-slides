// Lifting (slides "Parameterization", "Parameterization (cont.)", "Lifting in action"): F(x) = θᵀx' with x' = monomials
// of x. The ring around a zero-centred class becomes linearly separable in (x₁², x₂²); the full quadratic lifting
// (x₁², x₁x₂, x₂², x₁, x₂, 1) also handles other centres. θ is fitted by Newton-Raphson (IRLS) with a small penalty.
export function mount(el, PR) {
  const { C, Plot, layout, select, button, fmt, alpha, la, sigmoid, bars } = PR;
  const ui = layout(el, {
    title: 'Lifting: nonlinear in the data, linear in the parameters',
    caption: 'Blue dots: y = 1 (inner class), orange squares: y = 0 (ring). Left: the original space with the posterior ' +
      'g(θᵀx\') shaded and the boundary θᵀx\' = 0. Right: the same samples mapped to (x₁², x₂²). θ is fitted by Newton-Raphson ' +
      'on the chosen lifting (penalty λ‖θ‖², λ = 0.01, because the data are separable). Red rings: misclassified training samples. ' +
      'Below: the training errors of all three liftings on the current data. Click to add a sample of the selected class.',
  });
  const L = new Plot(ui.stage, { width: 340, height: 330, xlim: [-2.6, 2.6], ylim: [-2.6, 2.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const R = new Plot(ui.stage, { width: 340, height: 330, xlim: [0, 4.6], ylim: [0, 4.6], equal: true, xlabel: 'x₁²', ylabel: 'x₂²' });
  const errBars = bars(ui.stage, { width: 340, height: 170, ylabel: 'training errors', ymax: 20 });
  // the samples of the slide "Lifting in action"
  const IN = [[0.63, 0.05], [0.54, 0.4], [0.1, 0.28], [0, 0.84], [-0.24, 0.34], [-0.57, 0.12], [-0.56, -0.15], [-0.27, -0.24], [-0.27, -0.81], [0.13, -0.76], [0.2, -0.22], [0.64, -0.19]];
  const RING = [[1.61, 0.1], [1.6, 0.94], [1.38, 1.56], [0.77, 1.96], [0.19, 2.03], [-0.56, 2.04], [-1.07, 1.26], [-1.35, 1.07], [-1.82, 0.27], [-1.75, -0.23],
    [-1.63, -0.8], [-1.38, -1.34], [-0.82, -1.93], [-0.07, -2.11], [0.74, -2.01], [1.04, -1.33], [1.85, -1.05], [1.89, -0.3]];
  const slideData = () => [...IN.map(([a, b]) => [a, b, 1]), ...RING.map(([a, b]) => [a, b, 0])];
  let data = slideData(), theta = null, errs = {};
  const MAPS = {
    lin: { name: 'linear: (x₁, x₂, 1)', f: (a, b) => [a, b, 1] },
    sq: { name: 'squares: (x₁², x₂², 1)', f: (a, b) => [a * a, b * b, 1] },
    quad: { name: 'full quadratic: (x₁², x₁x₂, x₂², x₁, x₂, 1)', f: (a, b) => [a * a, a * b, b * b, a, b, 1] },
  };
  let map = 'sq', cls = '1';
  select(ui.controls, 'lifting x ↦ x\'', Object.entries(MAPS).map(([k, m]) => [k, m.name]), map, (v) => { map = v; fit(); });
  select(ui.controls, 'add class', [['1', 'y = 1 (blue)'], ['0', 'y = 0 (orange)']], cls, (v) => { cls = v; });
  button(ui.controls, 'Move inner class off-centre', () => { data = data.map((p, i) => (i < IN.length ? [p[0] + 0.7, p[1] + 0.5, p[2]] : p)); fit(); });
  button(ui.controls, 'Slide data', () => { data = slideData(); fit(); });
  L.onClick((x, y) => { data.push([x, y, +cls]); fit(); });
  // Newton-Raphson on L(θ) − λ‖θ‖²:  θ ← θ + (XᵀWX + 2λI)⁻¹ (Xᵀ(y − g) − 2λθ)
  function fitMap(m) {
    const X = data.map(([a, b]) => MAPS[m].f(a, b)), y = data.map((p) => p[2]), d = X[0].length, lam = 0.01;
    let th = new Array(d).fill(0);
    for (let it = 0; it < 50; it++) {
      const g = X.map((x) => sigmoid(la.dot(th, x)));
      const grad = th.map((t, j) => X.reduce((s, x, i) => s + (y[i] - g[i]) * x[j], 0) - 2 * lam * t);
      const H = Array.from({ length: d }, (_, j) => Array.from({ length: d }, (_, k) => X.reduce((s, x, i) => s + g[i] * (1 - g[i]) * x[j] * x[k], 0) + (j === k ? 2 * lam : 0)));
      const step = la.solve(H, grad);
      th = la.add(th, step);
      if (Math.hypot(...step) < 1e-9) break;
    }
    return th;
  }
  const nErr = (m, th) => data.filter(([a, b, y]) => (la.dot(th, MAPS[m].f(a, b)) > 0 ? 1 : 0) !== y).length;
  // fit all three liftings (for the comparison below), show the chosen one
  function fit() {
    for (const m in MAPS) { const th = fitMap(m); errs[m] = nErr(m, th); if (m === map) theta = th; }
    draw();
  }
  function draw() {
    const f = MAPS[map].f, F = (a, b) => la.dot(theta, f(a, b));
    L.clear().field((a, b) => alpha(F(a, b) > 0 ? C.base : C.orange, 0.06 + 0.2 * Math.abs(2 * sigmoid(F(a, b)) - 1)), 5).axes({ origin: true });
    L.contour(F, 0, { color: C.black, width: 2.5 });
    R.clear();
    if (map === 'sq') R.field((u, v) => alpha(theta[0] * u + theta[1] * v + theta[2] > 0 ? C.base : C.orange, 0.12), 6);
    R.axes();
    if (map === 'sq') R.hyperplane([theta[0], theta[1]], theta[2], { color: C.black, width: 2.5 });
    else R.text(2.3, 4.3, map === 'lin' ? 'no lifting: boundary is a line on the left' : 'boundary is a hyperplane in R⁶', { align: 'center', color: C.gray });
    for (const [a, b, y] of data) {
      const o = { color: y ? C.base : C.orange, shape: y ? 'o' : 's', r: 4, ring: (F(a, b) > 0 ? 1 : 0) !== y ? C.red : null };
      L.point(a, b, o); if (a * a < 4.6 && b * b < 4.6) R.point(a * a, b * b, o);
    }
    const err = errs[map];
    L.tag(L.xlim[0] + 0.05, L.ylim[1] - 0.05, `${err} of ${data.length} misclassified`, { baseline: 'top', color: err ? C.red : C.black });
    errBars.update(Object.entries(MAPS).map(([m]) => ({ label: { lin: 'linear', sq: 'squares', quad: 'full quadratic' }[m],
      sub: `x' ∈ R^${MAPS[m].f(0, 0).length}`, value: errs[m], color: m === map ? C.red : C.lightgray, highlight: m === map })));
    ui.readout.textContent = `θ = (${theta.map((t) => fmt(t, 2)).join(', ')})`;
  }
  fit();
}
