// More data? (Geek Break "More data? (1/2) Overlap sets an error floor" and "(2/2) Data reaches the floor, features
// lower it"): classes N(-0.5, 1) and N(0.5, 1) per feature, equal priors. A nearest-class-mean rule is learned from m
// samples (m/2 per class); its true error is computed exactly and compared with the floor, the Bayes error.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, rng, fmt, alpha } = PR;
  const sel = (...a) => { const s = PR.select(...a); s.set(a[3]); return s; };   // select with its initial value set
  const ui = layout(el, {
    title: 'Learning curve: the error drops with m -- down to the overlap',
    caption: 'Left: the class densities (blue: class 1, orange: class 2), the training samples (ticks / points), the learned ' +
      'boundary (black, halfway between the estimated means) and the best boundary (dashed). Gray: the Bayes error. Right: ' +
      'mean true error over 400 training sets for each m (blue: one feature, orange: two independent features), dashed: ' +
      'the floors 30.9 % and 24.0 %; the black ring is the training set on the left.',
  });
  const left = new Plot(ui.stage, { width: 340, height: 280, xlim: [-3.5, 3.5], ylim: [-0.06, 0.46], xlabel: 'x₁', ylabel: '' });
  const right = new Plot(ui.stage, { width: 340, height: 280, xlim: [0.2, 3.1], ylim: [0.2, 0.45], xlabel: 'log₁₀ m', ylabel: 'test error' });
  const MS = [2, 4, 6, 10, 20, 40, 100, 200, 1000];
  const mi = slider(ui.controls, 'training samples m', { min: 0, max: MS.length - 1, step: 1, value: 3, format: (v) => String(MS[v]) }, newSet);
  const dim = sel(ui.controls, 'features', [['1', 'x₁ only'], ['2', 'x₁ and x₂']], '1', newSet);
  button(ui.controls, 'New training set', newSet);
  const Phi = (x) => { const t = 1 / (1 + 0.2316419 * Math.abs(x)), d = 0.3989422804 * Math.exp(-x * x / 2); const p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return x > 0 ? 1 - p : p; };
  const MU = (k, d) => new Array(d).fill(k ? 0.5 : -0.5);
  // nearest-mean rule w^T x + b > 0 -> class 2; exact error for N(mu_k, I) classes with equal priors
  function rule(m1, m2) { const w = m2.map((v, i) => v - m1[i]); return { w, b: -w.reduce((s, wi, i) => s + wi * (m1[i] + m2[i]) / 2, 0) }; }
  function trueError({ w, b }, d) {
    const n = Math.hypot(...w) || 1e-12, s = (mu) => (w.reduce((t, wi, i) => t + wi * mu[i], 0) + b) / n;
    return 0.5 * Phi(s(MU(0, d))) + 0.5 * Phi(-s(MU(1, d)));
  }
  function sample(r, m, d) {
    const X = [];
    for (let k = 0; k < 2; k++) for (let i = 0; i < m / 2; i++) X.push([MU(k, d).map((v) => v + r.normal()), k]);
    return X;
  }
  function learn(X, d) { const m = [0, 1].map((k) => { const S = X.filter((x) => x[1] === k); return Array.from({ length: d }, (_, i) => S.reduce((s, x) => s + x[0][i], 0) / S.length); }); return rule(m[0], m[1]); }
  // learning curves (Monte Carlo, 400 training sets per m)
  const r0 = rng(1), curves = [1, 2].map((d) => MS.map((m) => { let s = 0; for (let t = 0; t < 400; t++) s += trueError(learn(sample(r0, m, d), d), d); return s / 400; }));
  let seed = 3, X = [], R = null;
  function newSet() { const d = +dim.get(); X = sample(rng(++seed), MS[Math.round(mi.get())], d); R = learn(X, d); draw(); }
  const g = (x, m) => Math.exp(-0.5 * (x - m) ** 2) / Math.sqrt(2 * Math.PI);
  function draw() {
    const d = +dim.get(), err = trueError(R, d);
    left.clear();
    if (d === 1) {
      left.setLimits([-3.5, 3.5], [-0.06, 0.46]); left.ylabel = 'p(x|y)';
      left.line([[-3.5, 0], ...Array.from({ length: 71 }, (_, i) => { const x = -3.5 + i * 0.1; return [x, Math.min(g(x, -0.5), g(x, 0.5))]; }), [3.5, 0]], { fill: alpha(C.gray, 0.35), width: 0 });
      left.axes({ yticks: [0, 0.2, 0.4] });
      left.fn((x) => g(x, -0.5), { color: C.base, width: 2.5 }); left.fn((x) => g(x, 0.5), { color: C.orange, width: 2.5 });
      left.line([[0, 0], [0, 0.44]], { color: C.black, width: 1.5, dash: [5, 4] });
      for (const [x, k] of X.slice(0, 200)) left.line([[x[0], -0.05], [x[0], -0.015]], { color: PR.CLASS[k], width: 1.5 });
      const t = -R.b / R.w[0];
      if (Number.isFinite(t) && Math.abs(t) < 3.5) left.line([[t, 0], [t, 0.44]], { color: C.black, width: 2.5 });
    } else {
      left.setLimits([-3.5, 3.5], [-3, 3], true); left.ylabel = 'x₂';
      left.field((u, v) => alpha(R.w[0] * u + R.w[1] * v + R.b > 0 ? C.orange : C.base, 0.12), 6);
      left.axes();
      left.line([[-3, 3], [3, -3]], { color: C.black, width: 1.5, dash: [5, 4] });
      left.hyperplane(R.w, R.b, { color: C.black, width: 2.5 });
      for (const [x, k] of X.slice(0, 200)) left.point(x[0], x[1], { color: PR.CLASS[k], shape: k ? 's' : 'o', r: 3 });
    }
    right.clear().axes({ xticks: [0.5, 1, 1.5, 2, 2.5, 3], yticks: [0.2, 0.25, 0.3, 0.35, 0.4, 0.45] });
    right.line([[0.2, 0.309], [3.1, 0.309]], { color: C.gray, dash: [5, 4], width: 1.5 });
    right.line([[0.2, 0.240], [3.1, 0.240]], { color: C.gray, dash: [5, 4], width: 1.5 });
    curves.forEach((cv, i) => { right.line(cv.map((e, j) => [Math.log10(MS[j]), e]), { color: PR.CLASS[i], width: 2 }); cv.forEach((e, j) => right.point(Math.log10(MS[j]), e, { color: PR.CLASS[i], r: 3 })); });
    right.point(Math.log10(MS[Math.round(mi.get())]), Math.min(0.45, err), { color: C.black, shape: 'ring', r: 7 });
    right.tag(0.2, 0.309, 'floor 30.9 %', { baseline: 'bottom', size: 10, color: C.gray });
    right.tag(0.2, 0.240, 'floor 24.0 %', { baseline: 'bottom', size: 10, color: C.gray });
    const xm = Math.log10(MS[Math.round(mi.get())]);
    right.tag(Math.min(xm + 0.08, 2.2), Math.min(0.45, err) + 0.012, `this set: ${fmt(100 * err, 3)} %`, { baseline: 'bottom', size: 11 });
    right.tag(0.2, 0.45, `mean for m = ${MS[Math.round(mi.get())]}: ${fmt(100 * curves[d - 1][Math.round(mi.get())], 3)} %`, { baseline: 'top', size: 11, color: PR.CLASS[d - 1] });
    ui.readout.textContent = '';
  }
  newSet();
}
