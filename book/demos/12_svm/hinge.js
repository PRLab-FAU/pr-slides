// Optimal slack = hinge loss, and the soft-margin SVM as loss plus regularizer (Geek Breaks "Where did the constraints
// go? (1/2) Optimal slack" and "(2/2) Loss plus regularizer"). Toy data with three extra samples, as on the slides.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'The slack sits on the hinge: ξᵢ = max(0, 1 - zᵢ) with zᵢ = yᵢ f(xᵢ)',
    caption: 'Left: the green region is the set of allowed slacks (ξᵢ ≥ 0 and ξᵢ ≥ 1 - zᵢ); its lower edge is the hinge (orange). ' +
      'Dots: the samples of the toy data at the solution for the current μ (black ring: inside the street, red ring: misclassified). Right: street width 2/‖α‖₂ (blue) and total slack ' +
      'Σξᵢ (orange) over μ (log axis), the vertical line marks the current μ.',
  });
  const L = clipPlot(new Plot(ui.stage, { width: 330, height: 300, xlim: [-1.5, 3], ylim: [-0.3, 2.6], xlabel: 'zᵢ = yᵢ f(xᵢ)', ylabel: 'ξᵢ' }));
  const R = clipPlot(new Plot(ui.stage, { width: 360, height: 300, xlim: [-1.5, 2], ylim: [0, 10], xlabel: 'log₁₀ μ', ylabel: 'width, Σξ' }));
  const TOY = [[1, 1, -1], [3, 1, -1], [0, 0, -1], [2, -0.5, -1], [2, 3, 1], [1, 4, 1], [3.5, 3.5, 1], [2.5, 2.5, -1], [0.5, 2.2, -1], [1.5, 1.6, 1]];
  const X = TOY.map((p) => [p[0], p[1]]), y = TOY.map((p) => p[2]);
  const mu = slider(ui.controls, 'μ', { min: -1.5, max: 2, step: 0.05, value: 0, format: (v) => fmt(10 ** v) }, draw);
  function solve(m) {
    const s = svm(X, y, m), z = X.map((x, t) => y[t] * s.f(x)), xi = z.map((v) => Math.max(0, 1 - v));
    return { s, z, xi, width: 2 / Math.hypot(...s.w), slack: xi.reduce((a, b) => a + b, 0) };
  }
  const sweep = [];
  for (let e = -1.5; e <= 2.0001; e += 0.05) sweep.push([e, solve(10 ** e)]);
  function draw() {
    const m = 10 ** mu.get(), r = solve(m);
    L.clear();
    L.field((u, v) => (v >= Math.max(0, 1 - u) ? alpha(C.green, 0.15) : null), 5);
    L.axes({ origin: true });
    L.fn((u) => Math.max(0, 1 - u), { color: C.orange, width: 3 });
    r.z.forEach((z, t) => L.point(z, r.xi[t], { color: y[t] > 0 ? C.orange : C.base, shape: y[t] > 0 ? 'o' : 's', r: 4, ring: r.z[t] < 0 ? C.red : r.xi[t] > 1e-6 ? C.black : null }));
    L.text(1.4, 2.2, 'allowed ξᵢ', { color: C.darkgreen });
    R.clear().axes();
    R.line(sweep.map(([e, q]) => [e, Math.min(q.width, 10)]), { color: C.base, width: 2.5 });
    R.line(sweep.map(([e, q]) => [e, q.slack]), { color: C.orange, width: 2.5 });
    R.line([[mu.get(), 0], [mu.get(), 10]], { color: C.gray, width: 1, dash: [4, 4] });
    R.point(mu.get(), Math.min(r.width, 10), { color: C.base, r: 4 });
    R.point(mu.get(), r.slack, { color: C.orange, shape: 's', r: 4 });
    R.tag(1.95, 9.8, `width 2/‖α‖₂ = ${fmt(r.width)}`, { color: C.base, align: 'right', baseline: 'top', border: C.base });
    R.tag(1.95, 8.6, `Σξᵢ = ${fmt(r.slack)}`, { color: C.orange, align: 'right', baseline: 'top', border: C.orange });
    const n2 = r.s.w[0] ** 2 + r.s.w[1] ** 2;
    ui.readout.textContent = `μ = ${fmt(m)}:  ½‖α‖² + μ Σ max(0, 1 - zᵢ) = ${fmt(n2 / 2 + m * r.slack)}`;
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
