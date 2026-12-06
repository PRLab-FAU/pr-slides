// Training logistic regression (slides "Maximization of the log-likelihood function", "Hessian of the Log-Likelihood
// Function", "Newton-Raphson in Matrix Form", "Notes for the expert"): gradient ascent θ ← θ + η Xᵀ(y − g) vs. Newton /
// IRLS θ ← θ + (XᵀWX)⁻¹Xᵀ(y − g), W = diag(g(1 − g)), on the cross-entropy surface −L(θ) (+ λ‖θ‖²).
// Boundary through the origin (θ ∈ R², no intercept) so the whole objective can be drawn as a 2-D surface.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, checkbox, rng, fmt, alpha, la, sigmoid, clamp, trace } = PR;
  const ui = layout(el, {
    title: 'Gradient ascent vs. Newton-Raphson (IRLS) on the log-likelihood',
    caption: 'Left: blue dots y = 1, orange squares y = 0 (click to add one of the selected class); shaded: g(θᵀx), black: ' +
      'the boundary θᵀx = 0. Rings (optional): the Newton weights wᵢ = gᵢ(1 − gᵢ) -- large only near the boundary. Right: the ' +
      'cross-entropy −L(θ) + λ‖θ‖² over θ = (θ₁, θ₂), darker = smaller, with the path of the iterates. Click on the right to start elsewhere (default: θ⁽⁰⁾ = 0 as on the slide). ' +
      'Below: the objective (log scale) and ‖θ‖ over the iterations k.',
  });
  const Lp = new Plot(ui.stage, { width: 340, height: 340, xlim: [-3, 3], ylim: [-3, 3], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const Rp = new Plot(ui.stage, { width: 340, height: 340, xlim: [-6, 6], ylim: [-6, 6], equal: true, xlabel: 'θ₁', ylabel: 'θ₂' });
  const objT = trace(ui.stage, { width: 340, height: 220, xlabel: 'iteration k', ylabel: '−L(θ) + λ‖θ‖²', log: true });
  const normT = trace(ui.stage, { width: 340, height: 220, xlabel: 'iteration k', ylabel: '‖θ‖' });
  const make = (sep) => {
    const r = rng(sep ? 5 : 3), D = [];
    for (let i = 0; i < 18; i++) { const [a, b] = r.gauss2(sep ? [1.3, 0.9] : [0.6, 0.4], sep ? [[0.35, 0.1], [0.1, 0.35]] : [[0.5, 0.1], [0.1, 0.5]]); D.push([a, b, 1]); }
    for (let i = 0; i < 18; i++) { const [a, b] = r.gauss2(sep ? [-1.3, -0.9] : [-0.6, -0.4], sep ? [[0.35, 0.1], [0.1, 0.35]] : [[0.5, 0.1], [0.1, 0.5]]); D.push([a, b, 0]); }
    return sep ? D.filter(([a, b, y]) => (a + 0.7 * b > 0.25) === (y === 1) && Math.abs(a + 0.7 * b) > 0.25) : D;
  };
  let data = make(false), start = [0, 0], path = [], dataKey = 'overlap', method = 'newton', cls = '1', grid = null;
  select(ui.controls, 'data', [['overlap', 'overlapping classes'], ['sep', 'linearly separable']], dataKey, (v) => { dataKey = v; data = make(v === 'sep'); surface(); reset(); });
  select(ui.controls, 'method', [['newton', 'Newton-Raphson (IRLS)'], ['gd', 'gradient ascent']], method, (v) => { method = v; reset(); });
  const eta = slider(ui.controls, 'GD step size η', { min: 0.005, max: 0.3, step: 0.005, value: 0.05 }, () => reset());
  const lam = slider(ui.controls, 'penalty λ', { min: 0, max: 2, step: 0.05, value: 0 }, () => { surface(); reset(); });
  const showW = checkbox(ui.controls, 'show weights wᵢ', true, () => draw());
  select(ui.controls, 'add class', [['1', 'y = 1 (blue)'], ['0', 'y = 0 (orange)']], cls, (v) => { cls = v; });
  const anim = PR.animator(() => step(), 500);
  button(ui.controls, 'Step', () => { anim.stop(); step(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset', () => { anim.stop(); reset(); });
  Lp.onClick((x, y) => { data.push([x, y, +cls]); surface(); reset(); });
  Rp.onClick((x, y) => { start = [x, y]; reset(); });
  const sp = (z) => Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z)));
  const J = (t) => data.reduce((s, [a, b, y]) => { const z = t[0] * a + t[1] * b; return s + (y ? sp(-z) : sp(z)); }, 0) + lam.get() * (t[0] ** 2 + t[1] ** 2);
  // cross-entropy on a 61 x 61 grid; the plot reads it by bilinear interpolation (fast redraws)
  const NG = 60, T0 = -6, DT = 12 / NG;
  function surface() {
    grid = []; let lo = Infinity, hi = -Infinity;
    for (let i = 0; i <= NG; i++) { grid.push([]); for (let j = 0; j <= NG; j++) { const v = J([T0 + i * DT, T0 + j * DT]); grid[i].push(v); lo = Math.min(lo, v); hi = Math.max(hi, v); } }
    grid.lo = lo; grid.hi = hi;
  }
  const S = (u, v) => {
    const fi = clamp((u - T0) / DT, 0, NG - 1e-9), fj = clamp((v - T0) / DT, 0, NG - 1e-9), i = Math.floor(fi), j = Math.floor(fj), a = fi - i, b = fj - j;
    return (1 - a) * (1 - b) * grid[i][j] + a * (1 - b) * grid[i + 1][j] + (1 - a) * b * grid[i][j + 1] + a * b * grid[i + 1][j + 1];
  };
  function update(t) {
    const g = data.map(([a, b]) => sigmoid(t[0] * a + t[1] * b)), l = lam.get();
    const G = data.reduce((s, [a, b, y], i) => [s[0] + (y - g[i]) * a, s[1] + (y - g[i]) * b], [-2 * l * t[0], -2 * l * t[1]]);
    if (method === 'gd') return [t[0] + eta.get() * G[0], t[1] + eta.get() * G[1]];
    const H = data.reduce((M, [a, b], i) => { const w = g[i] * (1 - g[i]); return [[M[0][0] + w * a * a, M[0][1] + w * a * b], [M[1][0] + w * a * b, M[1][1] + w * b * b]]; },
      [[2 * l + 1e-9, 0], [0, 2 * l + 1e-9]]);
    return la.add(t, la.solve(H, G));      // θ + (XᵀWX + 2λI)⁻¹ (Xᵀ(y − g) − 2λθ)
  }
  function reset() { path = [[...start]]; draw(); }
  function step() {
    const t = path[path.length - 1];
    if (Math.hypot(...t) > 1e4 || path.length > 200) return false;
    const n = update(t); path.push(n); draw();
    return Math.hypot(n[0] - t[0], n[1] - t[1]) > 1e-7;
  }
  function draw() {
    const t = path[path.length - 1], { lo, hi } = grid;
    Lp.clear().field((x, y) => { const p = sigmoid(t[0] * x + t[1] * y); return alpha(p > 0.5 ? C.base : C.orange, 0.04 + 0.22 * Math.abs(2 * p - 1)); }, 5);
    Lp.axes({ origin: true });
    if (t[0] || t[1]) { Lp.hyperplane(t, 0, { color: C.black, width: 2.5 }); const n = Math.hypot(...t); Lp.arrow([0, 0], [1.2 * t[0] / n, 1.2 * t[1] / n], { color: C.blue, label: 'θ/‖θ‖' }); }
    for (const [a, b, y] of data) {
      const g = sigmoid(t[0] * a + t[1] * b);
      Lp.point(a, b, { color: y ? C.base : C.orange, shape: y ? 'o' : 's', r: 4 });
      if (showW.get()) Lp.point(a, b, { color: C.red, shape: 'ring', r: 4 + 40 * g * (1 - g) });
    }
    Rp.clear().field((u, v) => alpha(C.blue, 0.55 * (1 - Math.sqrt((S(u, v) - lo) / (hi - lo + 1e-12)))), 5).axes({ origin: true });
    for (const q of [0.01, 0.03, 0.07, 0.15, 0.3, 0.5, 0.75]) Rp.contour(S, lo + q * (hi - lo), { color: C.light, width: 1, n: 80 });
    const vis = path.filter(([u, v]) => Math.abs(u) <= 6 && Math.abs(v) <= 6);
    Rp.line(vis, { color: C.orange, width: 2 });
    vis.forEach(([u, v], i) => Rp.point(u, v, { color: i === vis.length - 1 ? C.black : C.orange, r: i === vis.length - 1 ? 5 : 3 }));
    const errs = data.filter(([a, b, y]) => (t[0] * a + t[1] * b > 0 ? 1 : 0) !== y).length;
    Lp.tag(Lp.xlim[1] - 0.05, Lp.ylim[0] + 0.05, `${errs} of ${data.length} misclassified`, { baseline: 'bottom', align: 'right', color: errs ? C.red : C.black });
    if (Math.hypot(...t) > 6) Rp.tag(Rp.xlim[0] + 0.1, Rp.ylim[1] - 0.1, 'θ has left the plot', { baseline: 'top', color: C.red });
    const col = method === 'gd' ? C.gray : C.base, K = Math.max(path.length - 1, 5);
    const lab = (v) => (path.length > 1 ? v : null);     // a label at k = 0 would cover the axis
    objT.update([{ values: path.map(J), color: col, label: lab(fmt(J(t), 4)) }], { xlim: [0, K] });
    normT.update([{ values: path.map((q) => Math.hypot(...q)), color: col, label: lab(fmt(Math.hypot(...t), 3)) }], { xlim: [0, K] });
    ui.readout.textContent = `k = ${path.length - 1}:  θ = (${fmt(t[0])}, ${fmt(t[1])})`;
  }
  surface(); reset();
}
