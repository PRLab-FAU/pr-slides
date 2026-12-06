// Leave-one-out and support vectors (Geek Breaks "Few support vectors (1/3) Leave one out", "(2/3) Only support
// vectors can fail", "(3/3) A bound and a bonus"): removing a sample with λ = 0 changes nothing; only support vectors
// can be misclassified when left out, so the leave-one-out error is at most #SV/m. Toy data: 3/7, actual error 0.
export function mount(el, PR) {
  const { C, Plot, layout, select, button, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Leave one out: retrain without one sample, then classify it',
    caption: 'Left: gray = the SVM on all samples, black = retrained without the left-out sample (open marker), dashed = its margins. ' +
      'Ringed: support vectors of the full SVM. Right: yᵢ f₋ᵢ(xᵢ) of every sample when it is left out (orange: support vectors, ' +
      'blue: others), black ticks: yᵢ f(xᵢ) of the full SVM; below the red line = leave-one-out mistake.',
  });
  const DP = clipPlot(new Plot(ui.stage, { width: 380, height: 360, xlim: [-1, 4.5], ylim: [-1.2, 4.8], equal: true, xlabel: 'x₁', ylabel: 'x₂' }));
  const BP = clipPlot(new Plot(ui.stage, { width: 330, height: 300, xlim: [0.3, 7.7], ylim: [-1, 3], xlabel: 'sample', ylabel: 'yᵢ f₋ᵢ(xᵢ)' }));
  const TOY = [[1, 1, -1], [3, 1, -1], [0, 0, -1], [2, -0.5, -1], [2, 3, 1], [1, 4, 1], [3.5, 3.5, 1]];
  const EXTRA = [[2.5, 2.5, -1], [0.5, 2.2, -1], [1.5, 1.6, 1]];
  let data = TOY, c = Infinity;
  const which = select(ui.controls, 'data', [['hard', 'toy data, hard margin'], ['soft', 'toy data + 3, c = 1']], 'hard', (v) => {
    data = v === 'hard' ? TOY : [...TOY, ...EXTRA]; c = v === 'hard' ? Infinity : 1; fill(); out.set('0'); draw();
  });
  const out = select(ui.controls, 'leave out', [], '0', draw);
  button(ui.controls, 'Next sample', () => { out.set(String((+out.get() + 1) % data.length)); draw(); });
  function fill() {
    out.el.innerHTML = '';
    data.forEach((p, k) => { const o = document.createElement('option'); o.value = String(k); o.textContent = `${k + 1}: (${p[0]}, ${p[1]})`; out.el.append(o); });
  }
  function draw() {
    const X = data.map((p) => [p[0], p[1]]), y = data.map((p) => p[2]), k = +out.get() || 0, m = data.length;
    const full = svm(X, y, c);
    const loo = data.map((_, t) => { const s = svm(X.filter((_, u) => u !== t), y.filter((_, u) => u !== t), c); return { s, z: y[t] * s.f(X[t]) }; });
    const sv = full.lam.map((l) => l > 1e-6), cur = loo[k].s;
    DP.clear().axes();
    DP.hyperplane(full.w, full.a0, { color: C.gray, width: 2 });
    DP.hyperplane(cur.w, cur.a0 - 1, { color: C.orange, width: 1.5, dash: [6, 4] });
    DP.hyperplane(cur.w, cur.a0 + 1, { color: C.base, width: 1.5, dash: [6, 4] });
    DP.hyperplane(cur.w, cur.a0, { color: C.black, width: 2.5 });
    data.forEach((p, t) => {
      if (t === k) DP.point(p[0], p[1], { color: p[2] > 0 ? C.orange : C.base, shape: 'ring', r: 6, label: 'left out' });
      else drawSample(DP, C, p, p[2], { ring: sv[t] ? C.black : null });
    });
    BP.setLimits([0.3, m + 0.7], [Math.min(-1, ...loo.map((q) => q.z - 0.2)), Math.max(3, ...loo.map((q) => q.z + 0.3)) + 0.6]);
    BP.clear().axes({ xticks: data.map((_, t) => t + 1) });
    loo.forEach((q, t) => {
      const col = sv[t] ? C.orange : C.base;
      BP.line([[t + 0.7, 0], [t + 1.3, 0], [t + 1.3, q.z], [t + 0.7, q.z]], { color: t === k ? C.black : col, width: t === k ? 2 : 0, fill: alpha(col, 0.75) });
    });
    BP.line([[0.3, 0], [m + 0.7, 0]], { color: C.red, width: 1.5 });
    X.forEach((x, t) => { const z0 = y[t] * full.f(x); BP.line([[t + 0.6, z0], [t + 1.4, z0]], { color: C.black, width: 2 }); });
    const errors = loo.filter((q) => q.z <= 0).length, nsv = sv.filter(Boolean).length;
    const moved = Math.hypot(cur.w[0] - full.w[0], cur.w[1] - full.w[1]) + Math.abs(cur.a0 - full.a0) > 1e-3;
    BP.tag(BP.xlim[1], BP.ylim[1], `LOO error ${errors}/${m} ≤ #SV/m = ${nsv}/${m}`, { align: 'right', baseline: 'top', color: errors ? C.red : C.darkgreen, border: errors ? C.red : C.green });
    DP.tag(DP.xlim[1] - 0.05, DP.ylim[0] + 0.45, `y f₋ᵢ(xᵢ) = ${fmt(loo[k].z)}: ${loo[k].z <= 0 ? 'mistake' : 'correct'}`, { align: 'right', baseline: 'bottom', size: 10, color: loo[k].z <= 0 ? C.red : C.darkgreen, border: loo[k].z <= 0 ? C.red : C.green });
    DP.tag(DP.xlim[1] - 0.05, DP.ylim[0] + 0.05, `width 2/‖α‖₂ = ${fmt(2 / Math.hypot(...cur.w))} (all: ${fmt(2 / Math.hypot(...full.w))})`, { align: 'right', baseline: 'bottom', size: 10 });
    ui.readout.textContent = `left out sample ${k + 1} (λ = ${fmt(full.lam[k])}): ${moved ? 'the boundary moves' : 'the same boundary comes back'}`;
  }
  fill(); draw();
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
