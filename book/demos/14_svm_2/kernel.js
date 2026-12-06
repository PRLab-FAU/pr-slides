// Outlook: kernels (slide "Outlook: Kernels"): the dual and f(x) = Σ λᵢ yᵢ k(xᵢ, x) + α₀ use the samples only through
// inner products, so xᵢᵀxⱼ can be replaced by a kernel k(xᵢ, xⱼ) -- same SMO solver, curved boundary.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, rng, fmt, alpha, bars, column } = PR;
  const ui = layout(el, {
    title: 'Replace xᵢᵀxⱼ by a kernel k(xᵢ, xⱼ): the same dual, a curved boundary',
    caption: 'Blue squares y = -1, orange dots y = +1 (a ring around a blob: not linearly separable). Shaded: sign of f(x) = ' +
      'Σ λᵢ yᵢ k(xᵢ, x) + α₀; black: f = 0, dashed: f = ±1; ringed: support vectors (red ring: misclassified). Click to add a ' +
      'sample of the selected class. Right: number of support vectors (red part: training errors, which always have λᵢ = c) of ' +
      'the three kernels for the same data, σ and c (the chosen kernel is highlighted).',
  });
  const plot = clipPlot(new Plot(ui.stage, { width: 440, height: 400, xlim: [-3, 3], ylim: [-3, 3], equal: true, xlabel: 'x₁', ylabel: 'x₂' }));
  const col = column(ui.stage);
  const svB = bars(col, { width: 300, height: 240, ylabel: 'support vectors (red part: training errors)', format: (v) => String(Math.round(v)) });
  const kern = select(ui.controls, 'kernel', [['lin', 'linear xᵀx′'], ['poly', 'polynomial (1 + xᵀx′)²'], ['rbf', 'RBF exp(-‖x - x′‖²/(2σ²))']], 'poly', draw);
  const sig = slider(ui.controls, 'σ (RBF)', { min: 0.2, max: 3, step: 0.05, value: 1 }, draw);
  const cs = slider(ui.controls, 'c', { min: -1, max: 2, step: 0.1, value: 1, format: (v) => fmt(10 ** v) }, draw);
  const cls = select(ui.controls, 'click adds', [['1', 'y = +1 (orange)'], ['-1', 'y = -1 (blue)']], '1');
  function makeData() {
    const r = rng(5), D = [];
    for (let i = 0; i < 18; i++) { const p = r.gauss2([0, 0], [[0.35, 0], [0, 0.35]]); D.push([p[0], p[1], 1]); }
    for (let i = 0; i < 22; i++) { const t = r.uniform(0, 2 * Math.PI), rad = r.uniform(1.8, 2.5); D.push([rad * Math.cos(t), rad * Math.sin(t), -1]); }
    return D;
  }
  let data = makeData();
  button(ui.controls, 'Reset data', () => { data = makeData(); draw(); });
  plot.onClick((u, v) => { data.push([u, v, +cls.get()]); draw(); });
  const KNAMES = [['lin', 'linear'], ['poly', 'polynomial'], ['rbf', 'RBF']];
  const kernel = (kind, s2) => (kind === 'lin' ? (a, b) => a[0] * b[0] + a[1] * b[1] :
    kind === 'poly' ? (a, b) => (1 + a[0] * b[0] + a[1] * b[1]) ** 2 :
      (a, b) => Math.exp(-((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) / s2));
  function draw() {
    const kind = kern.get(), s2 = 2 * sig.get() ** 2;
    const X = data.map((p) => [p[0], p[1]]), y = data.map((p) => p[2]);
    plot.clear();
    if (!(y.some((v) => v > 0) && y.some((v) => v < 0))) {
      plot.axes(); data.forEach((p) => drawSample(plot, C, p, p[2]));
      svB.plot.clear();
      ui.readout.textContent = 'Add samples of both classes.'; return;
    }
    // all three kernels on the same data (for the comparison on the right)
    const res = {};
    for (const [k] of KNAMES) {
      const sk = svm(X, y, 10 ** cs.get(), kernel(k, s2), 5000);
      res[k] = { s: sk, err: X.filter((x, t) => y[t] * sk.f(x) <= 0).length, nsv: sk.lam.filter((l) => l > 1e-6).length };
    }
    const s = res[kind].s;
    const f = (u, v) => s.f([u, v]);
    plot.field((u, v) => (f(u, v) > 0 ? alpha(C.orange, 0.15) : alpha(C.base, 0.15)), 6);
    plot.axes();
    plot.contour(f, -1, { color: C.base, width: 1.2, dash: [5, 4], n: 60 });
    plot.contour(f, 1, { color: C.orange, width: 1.2, dash: [5, 4], n: 60 });
    plot.contour(f, 0, { color: C.black, width: 2.5, n: 60 });
    data.forEach((p, t) => drawSample(plot, C, p, p[2], { ring: y[t] * s.f(X[t]) <= 0 ? C.red : s.lam[t] > 1e-6 ? C.black : null }));
    // every training error has λ = c, i.e. it is a support vector: stack the errors inside the support-vector bar
    svB.update(KNAMES.map(([k, name]) => ({
      label: name, sub: `${res[k].err} error${res[k].err === 1 ? '' : 's'}`, highlight: k === kind,
      parts: [[res[k].err, k === kind ? C.red : '#eeb4bd'], [Math.max(0, res[k].nsv - res[k].err), k === kind ? C.base : C.lightgray]],
    })));
    ui.readout.textContent = kind === 'lin' ? 'Linear kernel: a straight line cannot separate ring and blob.' :
      kind === 'poly' ? '(1 + xᵀx′)² = φ(x)ᵀφ(x′), quadratic features: a conic section in ℝ²' :
        'RBF: infinite-dimensional features; small σ = very flexible boundary';
  }
  draw();
}

// ---------------------------------------------------------------- SVM helpers (self-contained copy)
// SMO (J. Platt 1998) with the maximal violating pair: maximizes the dual W(λ) = Σλ_i - ½ ΣΣ λ_i λ_j y_i y_j K(x_i, x_j)
// subject to 0 ≤ λ_i ≤ c and Σ λ_i y_i = 0 (c = Infinity: hard margin).
function makeSMO(X, y, c = Infinity, K = (a, b) => a[0] * b[0] + a[1] * b[1]) {
  const m = X.length, Km = X.map((a) => X.map((b) => K(a, b)));
  const lam = new Array(m).fill(0), G = new Array(m).fill(-1);   // G_t = y_t Σ_j λ_j y_j K_tj - 1 = -∂W/∂λ_t
  const eps = 1e-9;
  const up = (t) => (y[t] > 0 ? lam[t] < c - eps : lam[t] > eps);
  const low = (t) => (y[t] > 0 ? lam[t] > eps : lam[t] < c - eps);
  // -y_t G_t = y_t - Σ_j λ_j y_j K_tj: the offset α₀ that would put x_t exactly on its margin line
  function pair() {
    let i = -1, j = -1, vi = -Infinity, vj = Infinity;
    for (let t = 0; t < m; t++) {
      const v = -y[t] * G[t];
      if (up(t) && v > vi + 1e-12) { vi = v; i = t; }
      if (low(t) && v < vj - 1e-12) { vj = v; j = t; }
    }
    return { i, j, gap: i < 0 || j < 0 ? 0 : vi - vj };
  }
  // the pair moves along λ_i + y_i s, λ_j - y_j s (Σ λ y stays constant): W(s) = W + g s - ½ η s², s in [lo, hi]
  function segment(i, j) {
    const g = -y[i] * G[i] + y[j] * G[j], eta = Km[i][i] + Km[j][j] - 2 * Km[i][j];
    const range = (l, sg) => (sg > 0 ? [-l, c - l] : [l - c, l]);
    const [a1, b1] = range(lam[i], y[i]), [a2, b2] = range(lam[j], -y[j]);
    const lo = Math.max(a1, a2), hi = Math.min(b1, b2);
    const sOpt = eta > 1e-12 ? g / eta : (g > 0 ? Infinity : g < 0 ? -Infinity : 0);
    return { g, eta, lo, hi, sOpt, s: Math.min(hi, Math.max(lo, sOpt)) };
  }
  function apply(i, j, s) {
    const di = y[i] * s, dj = -y[j] * s;
    lam[i] += di; lam[j] += dj;
    for (let t = 0; t < m; t++) G[t] += y[t] * (y[i] * Km[t][i] * di + y[j] * Km[t][j] * dj);
  }
  function step() {
    const p = pair();
    if (p.i < 0 || p.j < 0 || p.gap < 1e-7) return null;
    const sg = segment(p.i, p.j);
    if (!isFinite(sg.s)) return null;
    apply(p.i, p.j, sg.s);
    return { i: p.i, j: p.j, s: sg.s };
  }
  const W = () => lam.reduce((s, l, t) => s + l - 0.5 * l * (G[t] + 1), 0);
  function offset() {
    let b = 0, n = 0, vi = -Infinity, vj = Infinity;
    for (let t = 0; t < m; t++) {
      const v = -y[t] * G[t];
      if (lam[t] > 1e-7 && lam[t] < c - 1e-7) { b += v; n++; }
      if (up(t)) vi = Math.max(vi, v);
      if (low(t)) vj = Math.min(vj, v);
    }
    if (n) return b / n;
    if (isFinite(vi) && isFinite(vj)) return (vi + vj) / 2;
    return isFinite(vi) ? vi : isFinite(vj) ? vj : 0;
  }
  return { lam, G, Km, pair, segment, apply, step, W, offset, m, c };
}
// solve to the end; ok = false if the KKT conditions are not reached (hard margin on non-separable data)
function svm(X, y, c = Infinity, K, maxIter = 20000) {
  const both = y.some((v) => v > 0) && y.some((v) => v < 0);
  if (!both || X.length < 2) return { ok: false, lam: X.map(() => 0), a0: 0, w: [0, 0], f: () => 0, single: true };
  const S = makeSMO(X, y, c, K);
  let it = 0, ok = false;
  for (; it < maxIter; it++) if (!S.step()) { ok = S.pair().gap < 1e-4; break; }
  const lam = S.lam, a0 = S.offset();
  const w = [0, 0];
  lam.forEach((l, t) => { w[0] += l * y[t] * X[t][0]; w[1] += l * y[t] * X[t][1]; });
  for (let d = 0; d < 2; d++) if (Math.abs(w[d]) < 1e-6) w[d] = 0;   // print 0 instead of 4e-8
  const f = K ? (x) => lam.reduce((s, l, t) => (l > 0 ? s + l * y[t] * K(X[t], x) : s), a0) : (x) => w[0] * x[0] + w[1] * x[1] + a0;
  if (c === Infinity && ok) ok = X.every((x, t) => y[t] * f(x) > 1 - 1e-3);
  return { ok, lam, a0, w, f, iters: it, W: S.W() };
}
// samples as on the slides: class y = -1 blue squares, class y = +1 orange dots
function drawSample(P, C, x, yi, opts = {}) {
  P.point(x[0], x[1], { color: yi > 0 ? C.orange : C.base, shape: yi > 0 ? 'o' : 's', ...opts });
}

// draw infinite lines only inside the plot area
function clipPlot(P) {
  const h = P.hyperplane.bind(P);
  P.hyperplane = (w, b, o) => { const c = P.ctx; c.save(); c.beginPath(); c.rect(P.m, P.m, P.W - 2 * P.m, P.H - 2 * P.m); c.clip(); h(w, b, o); c.restore(); return P; };
  return P;
}
