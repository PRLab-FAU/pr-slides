// Hard-margin SVM on draggable points (slides "Constrained Optimization Problem", "Maximum Margin and Convex Hulls",
// Geek Break "Wide streets (1/3)"). Default: the toy data of the slides, solution α = (0,1)^T, α₀ = -2, margin 2.
export function mount(el, PR) {
  const { C, Plot, layout, button, select, checkbox, fmt, alpha, bars, column } = PR;
  const ui = layout(el, {
    title: 'Maximum-margin hyperplane: minimize ½‖α‖₂² s.t. yᵢ(αᵀxᵢ + α₀) ≥ 1',
    caption: 'Blue squares: y = -1, orange dots: y = +1. Black: f = 0, dashed: f = ±1, shaded: the street. Ringed: support vectors ' +
      '(on the margin lines). Green arrow: shortest connection of the two convex hulls. Drag samples, click to add one of the ' +
      'selected class. Right: the multipliers λᵢ of the dual (only the support vectors have λᵢ > 0) and the constraint values ' +
      'yᵢ(αᵀxᵢ + α₀) ≥ 1 of every sample (dashed: 1; the support vectors sit exactly on it).',
  });
  const plot = clipPlot(new Plot(ui.stage, { width: 440, height: 380, xlim: [-1, 4.5], ylim: [-1.2, 4.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' }));
  const col = column(ui.stage);
  const lamBars = bars(col, { width: 320, height: 170, ylabel: 'λᵢ', format: (v) => (v > 1e-6 ? fmt(v, 2) : '0') });
  const conBars = bars(col, { width: 320, height: 190, ylabel: 'yᵢ(αᵀxᵢ + α₀)', format: (v) => fmt(v, 2) });
  const TOY = [[1, 1, -1], [3, 1, -1], [0, 0, -1], [2, -0.5, -1], [2, 3, 1], [1, 4, 1], [3.5, 3.5, 1]];
  let data = TOY.map((p) => [...p]);
  const hulls = checkbox(ui.controls, 'convex hulls', true, draw);
  const disks = checkbox(ui.controls, 'disks of radius M/2', false, draw);
  const cls = select(ui.controls, 'click adds', [['1', 'y = +1 (orange)'], ['-1', 'y = -1 (blue)']], '1');
  button(ui.controls, 'Remove non-support vectors', () => {
    const s = solve();
    if (s.ok) data = data.filter((_, t) => s.lam[t] > 1e-6);
    redrag(); draw();
  });
  button(ui.controls, 'Toy data', () => { data = TOY.map((p) => [...p]); redrag(); draw(); });
  plot.onClick((u, v) => { data.push([u, v, +cls.get()]); redrag(); draw(); });
  function redrag() { plot.draggables = []; data.forEach((p) => plot.draggable(() => p, (u, v) => { p[0] = u; p[1] = v; draw(); })); }
  const solve = () => svm(data.map((p) => [p[0], p[1]]), data.map((p) => p[2]));
  // convex hull (monotone chain)
  function hull(P) {
    const pts = P.map((p) => [p[0], p[1]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    if (pts.length < 3) return pts;
    const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lo = [], hi = [];
    for (const p of pts) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    for (const p of pts.slice().reverse()) { while (hi.length >= 2 && cr(hi[hi.length - 2], hi[hi.length - 1], p) <= 0) hi.pop(); hi.push(p); }
    return lo.slice(0, -1).concat(hi.slice(0, -1));
  }
  function draw() {
    plot.clear();
    const s = solve(), pos = data.filter((p) => p[2] > 0), neg = data.filter((p) => p[2] < 0);
    if (s.ok) {
      const { w, a0 } = s;
      plot.field((u, v) => (Math.abs(w[0] * u + w[1] * v + a0) < 1 ? alpha(C.base, 0.08) : null), 4);
    }
    plot.axes();
    if (hulls.get()) {
      for (const [P, col] of [[neg, C.base], [pos, C.orange]]) {
        const H = hull(P);
        if (H.length > 1) plot.line([...H, H[0]], { color: col, width: 1.5, fill: alpha(col, 0.15) });
      }
    }
    if (s.ok) {
      const { w, a0, lam } = s, M = 2 / Math.hypot(...w);
      if (disks.get()) {
        const ctx = plot.ctx, r = (M / 2) * (plot.X(1) - plot.X(0));
        data.forEach((p) => { ctx.save(); ctx.strokeStyle = alpha(p[2] > 0 ? C.orange : C.base, 0.6); ctx.fillStyle = alpha(p[2] > 0 ? C.orange : C.base, 0.08); ctx.beginPath(); ctx.arc(plot.X(p[0]), plot.Y(p[1]), r, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); ctx.restore(); });
      }
      plot.hyperplane(w, a0 - 1, { color: C.orange, width: 1.5, dash: [6, 4] });
      plot.hyperplane(w, a0 + 1, { color: C.base, width: 1.5, dash: [6, 4] });
      plot.hyperplane(w, a0, { color: C.black, width: 2.5 });
      // closest points of the hulls: λ-weighted means of the support vectors of each class
      const S = lam.reduce((t, l, k) => (data[k][2] > 0 ? t + l : t), 0);
      const pp = [0, 1].map((d) => lam.reduce((t, l, k) => (data[k][2] > 0 ? t + l * data[k][d] : t), 0) / S);
      const pn = [0, 1].map((d) => lam.reduce((t, l, k) => (data[k][2] < 0 ? t + l * data[k][d] : t), 0) / S);
      if (hulls.get()) plot.arrow(pn, pp, { color: C.green, width: 2.5 });
      data.forEach((p, k) => drawSample(plot, C, p, p[2], { ring: lam[k] > 1e-6 ? C.black : null }));
      const nsv = lam.filter((l) => l > 1e-6).length, short = data.length > 9;
      plot.tag(plot.xlim[1] - 0.05, plot.ylim[0] + 0.45, `α = (${fmt(w[0])}, ${fmt(w[1])}),  α₀ = ${fmt(a0)}`, { align: 'right', baseline: 'bottom' });
      plot.tag(plot.xlim[1] - 0.05, plot.ylim[0] + 0.05, `street width M = 2/‖α‖₂ = ${fmt(M)}`, { align: 'right', baseline: 'bottom', color: C.base, border: C.base });
      const clr = (k) => (data[k][2] > 0 ? C.orange : C.base);
      lamBars.update(data.map((p, k) => ({ label: short ? '' : String(k + 1), value: lam[k], color: clr(k), highlight: lam[k] > 1e-6 })));
      conBars.update(data.map((p, k) => ({ label: short ? '' : String(k + 1), value: p[2] * (w[0] * p[0] + w[1] * p[1] + a0), color: clr(k), highlight: lam[k] > 1e-6 })));
      conBars.plot.line([[0, 1], [data.length, 1]], { color: C.black, width: 1.2, dash: [4, 3] });
      ui.readout.textContent = `${nsv} support vectors of ${data.length} samples`;
    } else {
      data.forEach((p) => drawSample(plot, C, p, p[2]));
      lamBars.plot.clear(); conBars.plot.clear();
      if (!s.single) plot.tag(plot.xlim[0] + 0.1, plot.ylim[1] - 0.1, 'not linearly separable: no solution', { baseline: 'top', color: C.red, border: C.red });
      ui.readout.textContent = s.single ? 'Add samples of both classes.' :
        'Not linearly separable: yᵢ(αᵀxᵢ + α₀) ≥ 1 cannot hold for all i.';
    }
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
