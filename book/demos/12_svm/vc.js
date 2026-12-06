// VC dimension of lines and the margin bound (Geek Breaks "Wide streets (2/3) Capacity: the VC dimension" and
// "Wide streets (3/3) The margin limits the capacity"): try all 2^n labelings of n points; h <= min(D²/M², d) + 1.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Can lines shatter these points? -- and how the margin limits the capacity',
    caption: 'Left: drag the points. Middle: every labeling of the points (blue square = -1, orange dot = +1); a black line ' +
      'means a separating line exists (the maximum-margin one is drawn), a red cross means none exists. ' +
      'Right: the bound h ≤ min(D²/M², d) + 1 on the VC dimension of gap-tolerant lines (street width M, data in a ball of diameter D).',
  });
  const B = 2.5;
  const main = clipPlot(new Plot(ui.stage, { width: 300, height: 300, xlim: [-B, B], ylim: [-B, B], equal: true, xlabel: 'x₁', ylabel: 'x₂' }));
  let grid = new Plot(ui.stage, { width: 340, height: 176, xlim: [0, 4], ylim: [0, 2], margin: 6 });
  const bound = clipPlot(new Plot(ui.stage, { width: 340, height: 260, xlim: [0, 1], ylim: [0, 3.2], xlabel: 'M/D', ylabel: 'log₁₀ bound on h' }));
  const PRESETS = {
    3: [[-1.5, -1], [1.5, -1], [-0.5, 1.6]],
    4: [[-1.3, -1.3], [1.3, 1.3], [1.3, -1.3], [-1.3, 1.3]],
    c: [[-1.8, -1.2], [0, 0], [1.8, 1.2]],
  };
  let pts = PRESETS[3].map((p) => [...p]);
  const which = select(ui.controls, 'points', [['3', '3 points'], ['4', '4 points (XOR)'], ['c', '3 collinear points']], '3', (v) => {
    pts = PRESETS[v].map((p) => [...p]); redrag(); draw();
  });
  const dd = slider(ui.controls, 'dimension d', { min: 0.3, max: 3, step: 0.01, value: 3, format: (v) => Math.round(10 ** v).toString() }, draw);
  const md = slider(ui.controls, 'M/D', { min: 0.02, max: 1, step: 0.01, value: 0.2 }, draw);
  button(ui.controls, 'Reset', () => { which.set('3'); pts = PRESETS[3].map((p) => [...p]); redrag(); draw(); });
  function redrag() { main.draggables = []; pts.forEach((p) => main.draggable(() => p, (u, v) => { p[0] = u; p[1] = v; draw(); })); }
  // segment of the line w^T x + b = 0 inside the box [-B, B]^2
  function clip(w, b) {
    const P = [];
    if (Math.abs(w[1]) > 1e-12) for (const x of [-B, B]) { const yv = -(b + w[0] * x) / w[1]; if (Math.abs(yv) <= B) P.push([x, yv]); }
    if (Math.abs(w[0]) > 1e-12) for (const yv of [-B, B]) { const x = -(b + w[1] * yv) / w[0]; if (Math.abs(x) <= B) P.push([x, yv]); }
    return P.length >= 2 ? [P[0], P[P.length - 1]] : null;
  }
  function draw() {
    const n = pts.length, L = 1 << n, cols = 4, rows = L / cols;
    main.clear().axes();
    pts.forEach((p, k) => main.point(p[0], p[1], { color: C.gray, r: 6, label: String(k + 1) }));
    if (grid.ylim[1] !== rows) {   // 2 rows for 3 points, 4 rows for 4 points
      const old = grid.canvas;
      grid = new Plot(ui.stage, { width: 340, height: 12 + 82 * rows, xlim: [0, cols], ylim: [0, rows], margin: 6 });
      if (old.replaceWith) old.replaceWith(grid.canvas);
    }
    grid.clear();
    let shattered = 0;
    for (let lab = 0; lab < L; lab++) {
      const y = pts.map((_, k) => ((lab >> k) & 1 ? 1 : -1));
      const r = Math.floor(lab / cols), c = lab % cols, oy = rows - 1 - r;
      const T = (p) => [c + 0.08 + 0.84 * (p[0] + B) / (2 * B), oy + 0.08 + 0.84 * (p[1] + B) / (2 * B)];
      grid.line([T([-B, -B]), T([B, -B]), T([B, B]), T([-B, B]), T([-B, -B])], { color: C.lightgray, width: 1 });
      const single = y.every((v) => v === y[0]);
      const s = single ? null : svm(pts, y);
      const ok = single || s.ok;
      if (ok) shattered++;
      if (s && s.ok) { const seg = clip(s.w, s.a0); if (seg) grid.line(seg.map(T), { color: C.black, width: 1.5 }); }
      pts.forEach((p, k) => { const q = T(p); grid.point(q[0], q[1], { color: y[k] > 0 ? C.orange : C.base, shape: y[k] > 0 ? 'o' : 's', r: 3.5 }); });
      if (!ok) { const a = T([-B * 0.7, -B * 0.7]), b = T([B * 0.7, B * 0.7]), cc = T([-B * 0.7, B * 0.7]), d = T([B * 0.7, -B * 0.7]); grid.line([a, b], { color: alpha(C.red, 0.8), width: 2 }); grid.line([cc, d], { color: alpha(C.red, 0.8), width: 2 }); }
    }
    // margin bound
    const d = Math.round(10 ** dd.get()), m = md.get();
    bound.clear().axes({ yticks: [0, 1, 2, 3] });
    bound.fn((t) => Math.log10(Math.min(1 / (t * t), d) + 1), { color: C.orange, width: 2.5, domain: [0.02, 1] });
    bound.fn((t) => Math.log10(d + 1), { color: C.gray, width: 1, dash: [4, 4], domain: [0.02, 1] });
    const hb = Math.min(1 / (m * m), d) + 1;
    bound.point(m, Math.log10(hb), { color: C.orange, r: 5 });
    const hy = Math.log10(hb), hi = hy > 2.6;
    bound.tag(m + (m > 0.5 ? -0.03 : 0.03), hy + (hi ? -0.08 : 0.08), `h ≤ min(${fmt(1 / (m * m), 3)}, ${d}) + 1 = ${fmt(hb, 3)}`, { color: C.orange, baseline: hi ? 'top' : 'bottom', align: m > 0.5 ? 'right' : 'left', border: C.orange });
    const dy = Math.log10(d + 1);
    bound.tag(0.98, dy + (dy > 2.85 ? -0.04 : 0.04), `without margin: d + 1 = ${d + 1}`, { color: C.gray, size: 10, align: 'right', baseline: dy > 2.85 ? 'top' : 'bottom' });
    main.tag(-B + 0.1, -B + 0.5, `${shattered} of ${L} labelings separable`, { baseline: 'bottom', color: shattered === L ? C.darkgreen : C.red, border: shattered === L ? C.green : C.red });
    main.tag(-B + 0.1, -B + 0.08, shattered === L ? `the ${n} points are shattered` : 'not shattered', { baseline: 'bottom', size: 10, color: shattered === L ? C.darkgreen : C.red });
    ui.readout.textContent = '';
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
