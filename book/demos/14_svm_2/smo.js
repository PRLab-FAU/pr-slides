// SMO step by step (Geek Break "Solving the dual (3/3) Repeat until KKT holds"): pick the maximal violating pair, solve
// it exactly, repeat. On the hard-margin toy data W climbs 0, 0.4, 0.48, 0.496, ... → 0.5 (error / 5 per step) and ends
// at λ = 0.5 for (2,3) and 0.25 for (1,1), (3,1).
export function mount(el, PR) {
  const { C, Plot, layout, button, select, fmt, alpha, bars, column } = PR;
  const ui = layout(el, {
    title: 'Sequential Minimal Optimization: one pair of multipliers per step',
    caption: 'Left: blue squares y = -1, orange dots y = +1; the pair of the last step is ringed red; numbers are the current λᵢ; ' +
      'black line: the boundary of the current λ (α = Σλᵢyᵢxᵢ). Right: distance of the dual value to its optimum, ' +
      'log₁₀(W* - W), per step, and the current multipliers λᵢ (red: the pair of the last step; dashed: the box c). Click to add a ' +
      'sample of the selected class (this restarts at λ = 0).',
  });
  const DP = clipPlot(new Plot(ui.stage, { width: 400, height: 360, xlim: [-1, 4.5], ylim: [-1.2, 4.8], equal: true, xlabel: 'x₁', ylabel: 'x₂' }));
  const col = column(ui.stage);
  const EP = clipPlot(new Plot(col, { width: 320, height: 200, xlim: [0, 12], ylim: [-6, 0.5], xlabel: 'SMO step', ylabel: 'log₁₀(W* - W)' }));
  const LB = bars(col, { width: 320, height: 160, ylabel: 'λᵢ', format: (v) => (v > 1e-9 ? fmt(v, 2) : '') });
  const TOY = [[1, 1, -1], [3, 1, -1], [0, 0, -1], [2, -0.5, -1], [2, 3, 1], [1, 4, 1], [3.5, 3.5, 1]];
  const EXTRA = [[2.5, 2.5, -1], [0.5, 2.2, -1], [1.5, 1.6, 1]];
  let data = TOY.map((p) => [...p]);
  const cs = select(ui.controls, 'c', [['inf', 'hard margin (c = ∞)'], ['1', 'c = 1'], ['0.1', 'c = 0.1']], 'inf', reset);
  const cls = select(ui.controls, 'click adds', [['1', 'y = +1 (orange)'], ['-1', 'y = -1 (blue)']], '1');
  button(ui.controls, 'Step', () => { anim.stop(); step(); });
  const anim = PR.animator(() => step(), 500);
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset λ = 0', () => { anim.stop(); reset(); });
  button(ui.controls, 'Toy data', () => { anim.stop(); data = TOY.map((p) => [...p]); cs.set('inf'); reset(); });
  button(ui.controls, 'Toy data + 3 (c = 1)', () => { anim.stop(); data = [...TOY, ...EXTRA].map((p) => [...p]); cs.set('1'); reset(); });
  DP.onClick((u, v) => { anim.stop(); data.push([u, v, +cls.get()]); reset(); });
  let S, X, y, Wstar, hist, last, ok;
  function reset() {
    X = data.map((p) => [p[0], p[1]]); y = data.map((p) => p[2]);
    const c = cs.get() === 'inf' ? Infinity : +cs.get();
    const full = svm(X, y, c);
    ok = !full.single && (c < Infinity || full.ok);
    Wstar = full.W;
    S = ok ? makeSMO(X, y, c) : null;
    hist = ok ? [S.W()] : []; last = null;
    draw();
  }
  function step() {
    if (!S) return false;
    const r = S.step();
    if (!r) { draw(); return false; }
    last = r; hist.push(S.W()); draw();
    return hist.length < 200;
  }
  function draw() {
    DP.clear().axes();
    if (!S) {
      data.forEach((p) => drawSample(DP, C, p, p[2]));
      ui.readout.textContent = 'Hard margin: not linearly separable (or one class missing): choose c = 1.';
      EP.clear().axes(); LB.plot.clear(); return;
    }
    const lam = S.lam, w = [0, 0];
    lam.forEach((l, t) => { w[0] += l * y[t] * X[t][0]; w[1] += l * y[t] * X[t][1]; });
    if (Math.hypot(...w) > 1e-9) {
      const a0 = S.offset();
      DP.hyperplane(w, a0 - 1, { color: C.orange, width: 1.2, dash: [6, 4] });
      DP.hyperplane(w, a0 + 1, { color: C.base, width: 1.2, dash: [6, 4] });
      DP.hyperplane(w, a0, { color: C.black, width: 2.2 });
    }
    data.forEach((p, t) => {
      drawSample(DP, C, p, p[2], { ring: last && (t === last.i || t === last.j) ? C.red : null });
      if (lam[t] > 1e-9) DP.text(p[0] + 0.15, p[1] - 0.25, fmt(lam[t], 3), { size: 10 });
    });
    const n = hist.length;
    EP.setLimits([0, Math.max(12, n + 1)], [-6, 0.5]);
    EP.clear().axes({ yticks: [-6, -5, -4, -3, -2, -1, 0] });
    const pts = hist.map((v, k) => [k, Math.log10(Math.max(Wstar - v, 1e-6))]);
    EP.line(pts, { color: C.orange, width: 1.5 });
    pts.forEach((p) => EP.point(p[0], p[1], { color: C.orange, r: 3 }));
    const gap = S.pair().gap, done = gap < 1e-7;
    EP.tag(EP.xlim[1], 0.45, `W = ${fmt(S.W(), 5)}  (W* = ${fmt(Wstar, 5)})`, { align: 'right', baseline: 'top', size: 10, color: C.orange, border: C.orange });
    if (done) EP.tag(EP.xlim[1], -0.35, 'KKT holds: done', { align: 'right', baseline: 'top', size: 10, color: C.darkgreen, border: C.green });
    const inPair = (t) => last && (t === last.i || t === last.j);
    barsUpdate(LB, lam.map((l, t) => ({ label: data.length > 12 ? '' : String(t + 1), value: l, color: inPair(t) ? C.red : (y[t] > 0 ? C.orange : C.base), highlight: inPair(t) })), 0.5, C, (v) => (v > 1e-9 ? fmt(v, 2) : ''));
    if (isFinite(S.c) && LB.plot.ylim[1] > S.c) LB.plot.line([[0, S.c], [data.length, S.c]], { color: C.red, width: 1, dash: [4, 3] });
    ui.readout.textContent = `step ${n - 1}` + (last ? `: pair ${last.i + 1} and ${last.j + 1}` : '') + `,  largest KKT violation ${fmt(gap)}`;
  }
  reset();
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
