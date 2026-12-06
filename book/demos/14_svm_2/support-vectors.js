// Support vectors and their multipliers (slides "Support Vectors", "Support Vectors (cont.)", "Dual Representation"):
// hard margin toy data: λ = 0.25, 0.25, 0.5, α = 0.5(2,3) - 0.25(1,1) - 0.25(3,1) = (0,1); soft margin (c = 1) with
// three extra samples: λ = 0.31, 0.2, 0.11 on the margin and λ = c for the four violators.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, button, select, fmt, alpha, bars, column } = PR;
  const ui = layout(el, {
    title: 'Support vectors: α = Σ λᵢ yᵢ xᵢ needs only the samples with λᵢ > 0',
    caption: 'Left: blue squares y = -1, orange dots y = +1, numbers: λᵢ from the dual. Black rings: 0 < λᵢ < c (exactly on the ' +
      'margin), red rings: λᵢ = c (inside the street or misclassified). Right: α built head to tail from the vectors λᵢyᵢxᵢ ' +
      'of the support vectors (orange: +1, blue: -1); it ends at α (dark blue). Below: Σλᵢ of each class (equal heights: ' +
      'Σλᵢyᵢ = 0) and the dual value next to the primal value (equal: zero gap). Drag samples, click to add one of the selected class.',
  });
  const DP = clipPlot(new Plot(ui.stage, { width: 400, height: 380, xlim: [-1, 4.5], ylim: [-1.2, 4.8], equal: true, xlabel: 'x₁', ylabel: 'x₂' }));
  const col = column(ui.stage);
  const VP = clipPlot(new Plot(col, { width: 320, height: 240, xlim: [-1, 2], ylim: [-1, 2], equal: true, xlabel: 'α₁', ylabel: 'α₂' }));
  const SB = bars(col, { width: 320, height: 150, format: (v) => fmt(v, 3) });
  const TOY = [[1, 1, -1], [3, 1, -1], [0, 0, -1], [2, -0.5, -1], [2, 3, 1], [1, 4, 1], [3.5, 3.5, 1]];
  const EXTRA = [[2.5, 2.5, -1], [0.5, 2.2, -1], [1.5, 1.6, 1]];
  let data = TOY.map((p) => [...p]);
  const hard = checkbox(ui.controls, 'hard margin (c = ∞)', true, draw);
  const cs = slider(ui.controls, 'c', { min: -1.5, max: 1.5, step: 0.05, value: 0, format: (v) => fmt(10 ** v) }, () => { hard.set(false); draw(); });
  const cls = select(ui.controls, 'click adds', [['1', 'y = +1 (orange)'], ['-1', 'y = -1 (blue)']], '1');
  button(ui.controls, 'Toy data (hard)', () => { data = TOY.map((p) => [...p]); hard.set(true); redrag(); draw(); });
  button(ui.controls, 'Toy data + 3 (c = 1)', () => { data = [...TOY, ...EXTRA].map((p) => [...p]); hard.set(false); cs.set(0); redrag(); draw(); });
  DP.onClick((u, v) => { data.push([u, v, +cls.get()]); redrag(); draw(); });
  function redrag() { DP.draggables = []; data.forEach((p) => DP.draggable(() => p, (u, v) => { p[0] = u; p[1] = v; draw(); })); }
  function draw() {
    const X = data.map((p) => [p[0], p[1]]), y = data.map((p) => p[2]), c = hard.get() ? Infinity : 10 ** cs.get();
    const s = svm(X, y, c);
    DP.clear(); VP.clear();
    if (!s.ok && (c === Infinity || s.single)) {
      DP.axes(); VP.axes({ origin: true });
      data.forEach((p) => drawSample(DP, C, p, p[2]));
      SB.plot.clear();
      ui.readout.textContent = s.single ? 'Add samples of both classes.' : 'Not linearly separable: no hard-margin solution -- switch off "hard margin".';
      return;
    }
    const { w, a0, lam } = s, tol = 1e-6;
    DP.field((u, v) => (Math.abs(w[0] * u + w[1] * v + a0) < 1 ? alpha(C.base, 0.08) : null), 4);
    DP.axes();
    DP.hyperplane(w, a0 - 1, { color: C.orange, width: 1.5, dash: [6, 4] });
    DP.hyperplane(w, a0 + 1, { color: C.base, width: 1.5, dash: [6, 4] });
    DP.hyperplane(w, a0, { color: C.black, width: 2.5 });
    const atC = (l) => isFinite(c) && l > c - 1e-6;
    data.forEach((p, t) => {
      const sv = lam[t] > tol;
      drawSample(DP, C, p, p[2], { ring: sv ? (atC(lam[t]) ? C.red : C.black) : null });
      DP.text(p[0] + 0.15, p[1] - 0.28, sv ? fmt(lam[t], 2) : '0', { size: 10, color: sv ? C.black : C.gray });
    });
    // head-to-tail sum of the support vector terms
    const terms = data.map((p, t) => [lam[t] * p[2] * p[0], lam[t] * p[2] * p[1], p[2]]).filter((_, t) => lam[t] > tol);
    const path = [[0, 0]];
    for (const v of terms) { const q = path[path.length - 1]; path.push([q[0] + v[0], q[1] + v[1]]); }
    const xs = path.map((p) => p[0]), ys = path.map((p) => p[1]);
    const lo = Math.min(...xs, ...ys, 0) - 0.3, hi = Math.max(...xs, ...ys, 0) + 0.3;
    VP.setLimits([lo, hi], [lo, hi], true);
    VP.axes({ origin: true });
    terms.forEach((v, k) => VP.arrow(path[k], path[k + 1], { color: v[2] > 0 ? C.orange : C.base, width: 2, head: 7 }));
    VP.arrow([0, 0], w, { color: C.blue, width: 3, label: 'α' });
    const sly = lam.reduce((t, l, k) => t + l * y[k], 0), n2 = w[0] ** 2 + w[1] ** 2;
    const xi = X.map((x, t) => Math.max(0, 1 - y[t] * s.f(x))), slack = xi.reduce((a, b) => a + b, 0);
    const dual = lam.reduce((a, b) => a + b, 0) - n2 / 2, primal = n2 / 2 + (isFinite(c) ? c * slack : 0);
    const nsv = lam.filter((l) => l > tol).length, nb = lam.filter((l) => atC(l)).length;
    const lp = lam.reduce((t, l, k) => (y[k] > 0 ? t + l : t), 0), ln = lam.reduce((t, l, k) => (y[k] < 0 ? t + l : t), 0);
    VP.tag(VP.xlim[1], VP.ylim[0], `α = (${fmt(w[0])}, ${fmt(w[1])}), α₀ = ${fmt(a0)}`, { align: 'right', baseline: 'bottom', size: 10, color: C.blue });
    SB.update([
      { label: 'Σλᵢ', sub: 'y = +1', value: lp, color: C.orange },
      { label: 'Σλᵢ', sub: 'y = -1', value: ln, color: C.base },
      { label: 'dual', sub: 'Σλᵢ - ½‖α‖²', value: dual, color: C.green },
      { label: 'primal', sub: isFinite(c) ? '½‖α‖² + cΣξᵢ' : '½‖α‖²', value: primal, color: C.darkgreen, highlight: Math.abs(primal - dual) < 1e-4 },
    ]);
    ui.readout.textContent = `${nsv} support vectors of ${data.length}` + (isFinite(c) ? ` (${nsv - nb} on the margin, ${nb} with λ = c)` : '') +
      `;  Σλᵢyᵢ = ${fmt(Math.abs(sly) < 1e-9 ? 0 : sly)}`;
  }
  redrag(); draw();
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
