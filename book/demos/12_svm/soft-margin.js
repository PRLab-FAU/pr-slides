// Soft-margin SVM with slack variables (slides "Non-linearly Separable Classes" and "(cont.)"): minimize
// ½‖α‖₂² + μ Σ ξ_i s.t. y_i(αᵀx_i + α₀) ≥ 1 - ξ_i, ξ_i ≥ 0. Default: toy data with three extra samples, μ = 1,
// solution α = (2,10)^T/13, α₀ = -29/13 and slacks 1.08, 0.54, 0.62, 1.77.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, select, fmt, alpha, bars, column } = PR;
  const ui = layout(el, {
    title: 'Soft margin: slack ξᵢ = max(0, 1 - yᵢ f(xᵢ)) and the weight μ',
    caption: 'Blue squares: y = -1, orange dots: y = +1. Black: f = 0, dashed: f = ±1. Each segment goes from a sample to its own ' +
      'margin line, its length is ξᵢ/‖α‖₂: green = inside the street but correct (0 < ξᵢ < 1), red = misclassified (ξᵢ > 1). ' +
      'Move μ (log scale), drag samples, click to add one of the selected class. Right: the slack ξᵢ of every sample ' +
      '(above the dashed line ξ = 1: misclassified), and the total slack Σξᵢ next to the number of training errors it bounds.',
  });
  const plot = clipPlot(new Plot(ui.stage, { width: 440, height: 400, xlim: [-1, 4.5], ylim: [-1.2, 4.8], equal: true, xlabel: 'x₁', ylabel: 'x₂' }));
  const col = column(ui.stage);
  const xiBars = bars(col, { width: 320, height: 200, ylabel: 'slack ξᵢ', format: (v) => (v > 1e-6 ? fmt(v, 2) : '') });
  const sumBars = bars(col, { width: 320, height: 170, ylabel: 'count / sum', format: (v) => fmt(v, 3) });
  const TOY = [[1, 1, -1], [3, 1, -1], [0, 0, -1], [2, -0.5, -1], [2, 3, 1], [1, 4, 1], [3.5, 3.5, 1], [2.5, 2.5, -1], [0.5, 2.2, -1], [1.5, 1.6, 1]];
  let data = TOY.map((p) => [...p]);
  const mu = slider(ui.controls, 'μ', { min: -1.5, max: 2, step: 0.05, value: 0, format: (v) => fmt(10 ** v) }, draw);
  const cls = select(ui.controls, 'click adds', [['1', 'y = +1 (orange)'], ['-1', 'y = -1 (blue)']], '1');
  button(ui.controls, 'Toy data', () => { data = TOY.map((p) => [...p]); mu.set(0); redrag(); draw(); });
  plot.onClick((u, v) => { data.push([u, v, +cls.get()]); redrag(); draw(); });
  function redrag() { plot.draggables = []; data.forEach((p) => plot.draggable(() => p, (u, v) => { p[0] = u; p[1] = v; draw(); })); }
  function draw() {
    plot.clear();
    const X = data.map((p) => [p[0], p[1]]), y = data.map((p) => p[2]), m = 10 ** mu.get();
    const s = svm(X, y, m);
    if (s.single) { plot.axes(); data.forEach((p) => drawSample(plot, C, p, p[2])); xiBars.plot.clear(); sumBars.plot.clear(); ui.readout.textContent = 'Add samples of both classes.'; return; }
    const { w, a0 } = s, n2 = w[0] ** 2 + w[1] ** 2;
    plot.field((u, v) => (Math.abs(w[0] * u + w[1] * v + a0) < 1 ? alpha(C.base, 0.08) : null), 4);
    plot.axes();
    plot.hyperplane(w, a0 - 1, { color: C.orange, width: 1.5, dash: [6, 4] });
    plot.hyperplane(w, a0 + 1, { color: C.base, width: 1.5, dash: [6, 4] });
    plot.hyperplane(w, a0, { color: C.black, width: 2.5 });
    let sum = 0, errors = 0;
    const xis = [];
    data.forEach((p, k) => {
      const f = w[0] * p[0] + w[1] * p[1] + a0, xi = Math.max(0, 1 - p[2] * f);
      sum += xi; xis.push(xi); if (p[2] * f < 0) errors++;
      if (xi > 1e-6) {
        const t = (f - p[2]) / n2, foot = [p[0] - t * w[0], p[1] - t * w[1]], col = xi > 1 ? C.red : C.darkgreen;
        plot.line([[p[0], p[1]], foot], { color: col, width: 2 });
        plot.text(p[0] + 0.12, p[1] + 0.12, `ξ=${xi.toFixed(2)}`, { color: col, size: 11 });
      }
    });
    data.forEach((p, k) => drawSample(plot, C, p, p[2], { ring: xis[k] > 1 ? C.red : null }));
    plot.tag(plot.xlim[1] - 0.05, plot.ylim[0] + 0.05, `street width 2/‖α‖₂ = ${fmt(2 / Math.sqrt(n2))}`, { align: 'right', baseline: 'bottom', color: C.base, border: C.base });
    const short = data.length > 12;
    barsUpdate(xiBars, xis.map((v, k) => ({ label: short ? '' : String(k + 1), value: v, color: v > 1 ? C.red : v > 1e-6 ? C.darkgreen : C.lightgray })), 1.25, C, (v) => (v > 1e-6 ? fmt(v, 2) : ''));
    if (xiBars.plot.ylim[1] > 1) xiBars.plot.line([[0, 1], [data.length, 1]], { color: C.red, width: 1.2, dash: [4, 3] });
    barsUpdate(sumBars, [
      { label: 'Σξᵢ', sub: 'total slack', value: sum, color: C.darkgreen, highlight: true },
      { label: 'errors', sub: 'yᵢf(xᵢ) < 0', value: errors, color: C.red },
      { label: 'ξᵢ > 0', sub: 'violators', value: xis.filter((v) => v > 1e-6).length, color: C.gray },
    ], 1, C, (v) => fmt(v, 3));
    ui.readout.textContent = `α = (${fmt(w[0])}, ${fmt(w[1])}), α₀ = ${fmt(a0)};  ½‖α‖² + μΣξᵢ = ${fmt(n2 / 2 + m * sum)}`;
  }
  redrag(); draw();
}


// bars(...).update with a minimum height of the value axis (the library scales the axis to the largest value, which
// fails when all values are 0)
function barsUpdate(B, items, minTop, C, format) {
  const top = Math.max(...items.map((it) => it.value)) * 1.25;
  if (top >= minTop) { B.update(items); return; }
  const P = B.plot;
  P.setLimits([0, items.length], [0, minTop]);
  P.clear().axes({ xticks: [] });
  items.forEach((it, i) => {
    const v = Math.max(0, it.value), col = it.color || C.base;
    if (v > 0) P.line([[i + 0.18, 0], [i + 0.18, v], [i + 0.82, v], [i + 0.82, 0]], { color: col, width: 1, fill: col + 'bf' });
    P.text(i + 0.5, v + minTop * 0.02, format(v), { align: 'center', baseline: 'bottom', size: it.highlight ? 13 : 12, color: it.highlight ? C.darkgreen : C.black });
    P.text(i + 0.5, -minTop * 0.02, it.label, { align: 'center', baseline: 'top', size: 10, color: C.gray });
    if (it.sub) P.text(i + 0.5, -minTop * 0.11, it.sub, { align: 'center', baseline: 'top', size: 9, color: C.gray });
  });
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
