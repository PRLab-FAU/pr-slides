// One SMO pair step by hand (Geek Breaks "Solving the dual (1/3) Too big for a generic solver" and "(2/3) One pair,
// solved by hand"): Σ λᵢyᵢ = 0 forbids moving one multiplier alone; two multipliers move along a segment of the box
// 0 ≤ λ ≤ c, and the dual W is a parabola along it. Slide example: pair (2,3), (1,1) from λ = 0: W(t) = 2t - 2.5t²,
// t = 0.4, W = 0.4; with c = 0.3 the step is clipped to t = 0.3, W = 0.375.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, checkbox, fmt, alpha, trace } = PR;
  const ui = layout(el, {
    title: 'Optimize two multipliers at a time: segment in the box, parabola along the segment',
    caption: 'Top left: hard-margin toy data, the chosen pair is ringed (i red, j green), numbers are the current λ. Top right: the ' +
      'plane (λᵢ, λⱼ) with the box [0, c]² (shaded) and the segment the pair can move along (λᵢyᵢ + λⱼyⱼ stays constant). ' +
      'Bottom left: the dual W along the segment; gray ring: unconstrained maximum, orange: the clipped step, red dashed: the ends ' +
      'of the segment. Bottom right: W after each applied step (dashed: the optimum W*). <i>Apply step</i> moves the pair, then ' +
      'choose the next pair.',
  });
  const DP = clipPlot(new Plot(ui.stage, { width: 340, height: 300, xlim: [-0.8, 4.3], ylim: [-1, 4.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' }));
  const BP = clipPlot(new Plot(ui.stage, { width: 300, height: 300, xlim: [-0.1, 1.2], ylim: [-0.1, 1.2], equal: true, xlabel: 'λᵢ', ylabel: 'λⱼ' }));
  const WP = clipPlot(new Plot(ui.stage, { width: 340, height: 250, xlim: [-0.2, 0.9], ylim: [-0.2, 0.6], xlabel: 'step s', ylabel: 'W' }));
  const HP = trace(ui.stage, { width: 300, height: 250, xlabel: 'applied steps', ylabel: 'W' });
  const TOY = [[1, 1, -1], [3, 1, -1], [0, 0, -1], [2, -0.5, -1], [2, 3, 1], [1, 4, 1], [3.5, 3.5, 1]];
  const X = TOY.map((p) => [p[0], p[1]]), y = TOY.map((p) => p[2]);
  const opts = TOY.map((p, k) => [String(k), `${k + 1}: (${p[0]}, ${p[1]}), y = ${p[2] > 0 ? '+1' : '-1'}`]);
  const si = select(ui.controls, 'i', opts, '4', draw);
  const sj = select(ui.controls, 'j', opts, '0', draw);
  const hard = checkbox(ui.controls, 'hard margin (no box)', true, reset);
  const cs = slider(ui.controls, 'box c', { min: 0.05, max: 1, step: 0.05, value: 0.3 }, () => { if (!hard.get()) reset(); });
  button(ui.controls, 'Apply step', () => {
    const i = +si.get(), j = +sj.get();
    if (i === j) return;
    const sg = S.segment(i, j);
    if (isFinite(sg.s)) S.apply(i, j, sg.s);
    steps++; hist.push(S.W()); draw();
  });
  button(ui.controls, 'Reset λ = 0', reset);
  let S, steps = 0, hist = [0], Wstar = 0.5;
  function reset() {
    const c = hard.get() ? Infinity : cs.get();
    S = makeSMO(X, y, c); steps = 0; hist = [S.W()]; Wstar = svm(X, y, c).W; draw();
  }
  function clipped(Q, f) { const c = Q.ctx; c.save(); c.beginPath(); c.rect(Q.m, Q.m, Q.W - 2 * Q.m, Q.H - 2 * Q.m); c.clip(); f(); c.restore(); }
  function drawHistory() {
    HP.update([{ points: [[0, Wstar], [Math.max(4, hist.length), Wstar]], color: C.gray, dash: [5, 4] }, { values: hist, color: C.base }],
      { xlim: [0, Math.max(4, hist.length)], ylim: [Math.min(0, ...hist) - 0.02, Wstar * 1.3 + 0.02] });
    HP.plot.tag(HP.plot.xlim[1], Wstar, `W* = ${fmt(Wstar, 3)}`, { align: 'right', baseline: 'bottom', size: 10, color: C.gray });
    HP.plot.tag(HP.plot.xlim[0] + 0.1, HP.plot.ylim[1], `after ${steps} step${steps === 1 ? '' : 's'}: W = ${fmt(S.W(), 4)}`, { baseline: 'top', color: C.base, border: C.base });
  }
  function draw() {
    const i = +si.get(), j = +sj.get(), c = S.c, lam = S.lam, W0 = S.W();
    // data
    const w = [0, 0]; lam.forEach((l, t) => { w[0] += l * y[t] * X[t][0]; w[1] += l * y[t] * X[t][1]; });
    DP.clear().axes();
    if (Math.hypot(...w) > 1e-9) clipped(DP, () => DP.hyperplane(w, S.offset(), { color: C.black, width: 2 }));
    X.forEach((x, t) => {
      drawSample(DP, C, x, y[t], { ring: t === i ? C.red : t === j ? C.green : null });
      DP.text(x[0] + 0.15, x[1] - 0.25, lam[t] > 1e-9 ? fmt(lam[t], 3) : '0', { size: 10, color: lam[t] > 1e-9 ? C.black : C.gray });
    });
    drawHistory();
    if (i === j) { BP.clear(); WP.clear(); ui.readout.textContent = 'Choose two different samples i ≠ j.'; return; }
    const sg = S.segment(i, j), top = isFinite(c) ? c * 1.15 : 1.2;
    BP.setLimits([-0.1 * top, top], [-0.1 * top, top], true);
    BP.clear();
    const bx = isFinite(c) ? c : top;
    BP.line([[0, 0], [bx, 0], [bx, bx], [0, bx], [0, 0]], { color: isFinite(c) ? C.black : alpha(C.gray, 0), width: 1.5, fill: alpha(C.base, 0.12) });
    BP.axes({ grid: false, origin: true });
    const pt = (s) => [lam[i] + y[i] * s, lam[j] - y[j] * s];
    const lo = Math.max(sg.lo, -3), hi = Math.min(sg.hi, 3);
    clipped(BP, () => {
      BP.line([pt(-3), pt(3)], { color: C.gray, width: 1, dash: [4, 4] });
      if (hi > lo + 1e-12) BP.line([pt(lo), pt(hi)], { color: y[i] !== y[j] ? C.orange : C.blue, width: 3 });
    });
    if (isFinite(sg.sOpt)) { const q = pt(sg.sOpt); BP.point(q[0], q[1], { color: C.gray, shape: 'ring', r: 6 }); }
    BP.point(lam[i], lam[j], { color: C.black, r: 4 });
    if (isFinite(sg.s)) { const q = pt(sg.s); BP.point(q[0], q[1], { color: C.orange, r: 5 }); }
    const same = y[i] === y[j];
    BP.tag(BP.xlim[1], BP.ylim[1], `${same ? 'λᵢ + λⱼ' : 'λᵢ - λⱼ'} = ${fmt(same ? lam[i] + lam[j] : lam[i] - lam[j], 3)} stays`, { align: 'right', baseline: 'top', size: 10, color: same ? C.blue : C.orange });
    // W along the segment
    const Wf = (s) => W0 + sg.g * s - 0.5 * sg.eta * s * s;
    const sx = [Math.min(lo, 0) - 0.1, Math.max(isFinite(sg.sOpt) ? sg.sOpt : 0, Math.min(hi, 1), 0.4) + 0.2];
    const ys = [Wf(sx[0]), Wf(sx[1]), Wf(0), isFinite(sg.sOpt) ? Wf(sg.sOpt) : Wf(0)];
    const yl = [Math.min(...ys, 0) - 0.05, Math.max(...ys) + 0.1 + 0.25 * (Math.max(...ys) - Math.min(...ys, 0))];
    WP.setLimits(sx, yl);
    WP.clear().axes({ origin: true });
    WP.fn(Wf, { color: C.base, width: 2.5 });
    for (const e of [sg.lo, sg.hi]) if (isFinite(e) && e > sx[0] && e < sx[1] && hi > lo + 1e-12) WP.line([[e, yl[0]], [e, yl[1]]], { color: C.red, width: 1, dash: [4, 4] });
    if (isFinite(sg.sOpt)) WP.point(sg.sOpt, Wf(sg.sOpt), { color: C.gray, shape: 'ring', r: 6 });
    if (isFinite(sg.s)) WP.point(sg.s, Wf(sg.s), { color: C.orange, r: 5 });
    WP.tag(sx[0], yl[1], `W(s) = ${fmt(W0, 3)} + ${fmt(sg.g, 3)}s - ½·${fmt(sg.eta, 3)}s²`, { baseline: 'top', size: 10 });
    if (hi > lo + 1e-12 && isFinite(sg.s)) WP.tag(sx[1], yl[1] - (yl[1] - yl[0]) * 0.1, `step s = ${fmt(sg.s)} → W = ${fmt(Wf(sg.s))}`, { align: 'right', baseline: 'top', size: 10, color: C.orange, border: C.orange });
    ui.readout.textContent = hi <= lo + 1e-12 ? 'The pair cannot move: the segment is a single point.' :
      `allowed s ∈ [${fmt(sg.lo)}, ${isFinite(sg.hi) ? fmt(sg.hi) + ']' : '∞)'}, maximum of W at s = ${fmt(sg.sOpt)}`;
  }
  reset();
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
