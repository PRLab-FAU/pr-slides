// Supervised SVM vs. Laplacian SVM with two labels (slide "Motivation", the clock data, and the LapSVM solution of
// "Laplacian Support Vector Machines (cont.)"): β = (2γ_A I + 2γ_I L K)⁻¹ J_Lᵀ Y λ, λ from the dual with matrix Q.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, rng, fmt, alpha, la } = PR;
  const ui = layout(el, {
    title: 'Few labels, many unlabeled samples: supervised SVM vs. Laplacian SVM',
    caption: 'Black dots: unlabeled samples; large blue dot: label +1, large orange square: label −1. Left: γ_I = 0, i.e. the ' +
      'ordinary SVM that sees only the labeled samples. Right: Laplacian SVM with the intrinsic norm fᵀLf of a k-NN graph over ' +
      'all samples (gray edges, weights e^(−d²/(2t²)) with t = mean neighbor distance). Shading: sign of f. Click near a sample ' +
      'to label it with the selected class (click again to remove the label). Red: samples whose sign of f disagrees with their ' +
      'hidden true class; the bar under the title shows the fraction that agrees.',
  });
  const opts = { width: 320, height: 355, xlim: [-3, 3], ylim: [-3, 3.7], equal: true };
  const A = new Plot(ui.stage, opts), B = new Plot(ui.stage, opts);
  let X = [], truth = [], labels = new Map();
  function makeData(kind) {
    const r = rng(kind === 'moons' ? 3 : 2); X = []; truth = [];
    if (kind === 'moons') {
      for (let i = 0; i < 50; i++) { const t = Math.PI * r(); X.push([1.6 * (Math.cos(t) - 0.5) + r.normal(0, 0.1), 1.6 * (Math.sin(t) - 0.25) + r.normal(0, 0.1)]); truth.push(1); }
      for (let i = 0; i < 50; i++) { const t = Math.PI * r(); X.push([1.6 * (0.5 - Math.cos(t)) + r.normal(0, 0.1), 1.6 * (0.25 - Math.sin(t)) + r.normal(0, 0.1)]); truth.push(-1); }
      labels = new Map([[0, truth[0]], [50, truth[50]]]);
    } else {   // "clock": ring (face) and two hands starting at the center
      for (let i = 0; i < 70; i++) { const t = 2 * Math.PI * i / 70 + r.normal(0, 0.02), R = 2.2 + r.normal(0, 0.07); X.push([R * Math.cos(t), R * Math.sin(t)]); truth.push(-1); }
      for (let i = 0; i < 14; i++) { X.push([r.normal(0, 0.05), 0.12 + 1.5 * i / 13]); truth.push(1); }
      for (let i = 0; i < 10; i++) { const s = 0.12 + 1.0 * i / 9; X.push([s * Math.cos(-0.5), s * Math.sin(-0.5) + r.normal(0, 0.04)]); truth.push(1); }
      for (let i = 0; i < 6; i++) { X.push([r.normal(0, 0.08), r.normal(0, 0.08)]); truth.push(1); }
      labels = new Map([[X.length - 1, 1], [17, -1]]);
    }
  }
  // SMO (LIBSVM working-set selection) for max Σλ − ½λᵀQλ, 0 ≤ λ ≤ C, Σ yλ = 0
  function smo(Q, y, Cb, eps = 1e-6, maxIt = 20000) {
    const m = y.length, a = new Array(m).fill(0), G = new Array(m).fill(-1);
    for (let it = 0; it < maxIt; it++) {
      let i = -1, j = -1, Gmax = -Infinity, Gmin = Infinity;
      for (let t = 0; t < m; t++) {
        const v = -y[t] * G[t], up = y[t] > 0 ? a[t] < Cb : a[t] > 0, low = y[t] > 0 ? a[t] > 0 : a[t] < Cb;
        if (up && v > Gmax) { Gmax = v; i = t; }
        if (low && v < Gmin) { Gmin = v; j = t; }
      }
      if (i < 0 || j < 0 || Gmax - Gmin < eps) break;
      const ai = a[i], aj = a[j];
      if (y[i] !== y[j]) {
        const q = Math.max(Q[i][i] + Q[j][j] + 2 * Q[i][j], 1e-12), d = (-G[i] - G[j]) / q, diff = a[i] - a[j];
        a[i] += d; a[j] += d;
        if (diff > 0) { if (a[j] < 0) { a[j] = 0; a[i] = diff; } } else if (a[i] < 0) { a[i] = 0; a[j] = -diff; }
        if (diff > 0) { if (a[i] > Cb) { a[i] = Cb; a[j] = Cb - diff; } } else if (a[j] > Cb) { a[j] = Cb; a[i] = Cb + diff; }
      } else {
        const q = Math.max(Q[i][i] + Q[j][j] - 2 * Q[i][j], 1e-12), d = (G[i] - G[j]) / q, sum = a[i] + a[j];
        a[i] -= d; a[j] += d;
        if (sum > Cb) { if (a[i] > Cb) { a[i] = Cb; a[j] = sum - Cb; } } else if (a[j] < 0) { a[j] = 0; a[i] = sum; }
        if (sum > Cb) { if (a[j] > Cb) { a[j] = Cb; a[i] = sum - Cb; } } else if (a[i] < 0) { a[i] = 0; a[j] = sum; }
      }
      const di = a[i] - ai, dj = a[j] - aj;
      for (let t = 0; t < m; t++) G[t] += Q[t][i] * di + Q[t][j] * dj;
    }
    let ub = Infinity, lb = -Infinity, s = 0, nf = 0;
    for (let t = 0; t < m; t++) {
      const yG = y[t] * G[t];
      if (a[t] >= Cb - 1e-9) { if (y[t] > 0) lb = Math.max(lb, yG); else ub = Math.min(ub, yG); }
      else if (a[t] <= 1e-9) { if (y[t] > 0) ub = Math.min(ub, yG); else lb = Math.max(lb, yG); }
      else { s += yG; nf++; }
    }
    return { a, b: -(nf ? s / nf : (isFinite(ub + lb) ? (ub + lb) / 2 : 0)) };
  }
  const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
  // graph Laplacian of the symmetrized k-NN graph
  function laplacian(k) {
    const m = X.length, W = X.map(() => new Array(m).fill(0));
    const nn = X.map((a, i) => X.map((b, j) => [d2(a, b), j]).filter(([, j]) => j !== i).sort((u, v) => u[0] - v[0]).slice(0, k));
    const t = nn.flat().reduce((s, [d]) => s + Math.sqrt(d), 0) / (m * k);
    nn.forEach((l, i) => l.forEach(([d, j]) => { const w = Math.exp(-d / (2 * t * t)); W[i][j] = w; W[j][i] = w; }));
    return { W, L: W.map((row, i) => row.map((v, j) => (i === j ? row.reduce((s, x) => s + x, 0) : 0) - v)) };
  }
  function lapsvm(K, L, gA, gI) {
    const m = X.length, idx = [...labels.keys()], y = idx.map((i) => labels.get(i));
    const LK = gI > 0 ? la.matmul(L, K) : null;
    const M = K.map((row, i) => row.map((_, j) => (gI > 0 ? 2 * gI * LK[i][j] : 0) + (i === j ? 2 * gA : 0)));
    const Bc = idx.map((i, c) => { const e = new Array(m).fill(0); e[i] = y[c]; return gI > 0 ? la.solve(M, e) : e.map((v) => v / (2 * gA)); });
    const KB = Bc.map((col) => la.matvec(K, col));
    const Q = idx.map((i, r) => idx.map((j, c) => 0.5 * (y[r] * KB[c][i] + y[c] * KB[r][j])));
    const { a, b } = smo(Q, y, 1);
    const beta = new Array(m).fill(0);
    Bc.forEach((col, c) => col.forEach((v, i) => { beta[i] += v * a[c]; }));
    return { beta, b };
  }
  function panel(P, model, title, W) {
    const f = (u, v) => { let s = model.b; for (let i = 0; i < X.length; i++) if (model.beta[i]) s += model.beta[i] * Math.exp(-d2(X[i], [u, v]) / (2 * sg.get() ** 2)); return s; };
    P.clear();
    P.field((u, v) => (f(u, v) > 0 ? alpha(C.base, .22) : alpha(C.orange, .22)), 5);
    P.contour(f, 0, { color: C.black, width: 2, n: 70 });
    if (W) for (let i = 0; i < X.length; i++) for (let j = i + 1; j < X.length; j++) if (W[i][j]) P.line([X[i], X[j]], { color: alpha(C.gray, 0.5), width: 0.8 });
    const ok = X.map((p, i) => Math.sign(f(p[0], p[1])) === truth[i]), nok = ok.filter(Boolean).length;
    X.forEach((p, i) => P.point(p[0], p[1], { color: ok[i] ? C.black : C.red, r: ok[i] ? 2 : 3 }));
    labels.forEach((yy, i) => P.point(X[i][0], X[i][1], { color: yy > 0 ? C.base : C.orange, shape: yy > 0 ? 'o' : 's', r: 7, ring: C.black }));
    // title and agreement with the hidden truth as a small bar
    const x0 = P.xlim[0] + 0.1, y0 = P.ylim[1] - 0.25, w = 2.2, fr = nok / X.length;
    P.tag(x0, y0, title, { size: 11 });
    P.line([[x0, y0 - 0.32], [x0 + w, y0 - 0.32], [x0 + w, y0 - 0.5], [x0, y0 - 0.5]], { color: C.gray, width: 1, fill: 'rgba(255,255,255,0.85)' });
    P.line([[x0, y0 - 0.32], [x0 + w * fr, y0 - 0.32], [x0 + w * fr, y0 - 0.5], [x0, y0 - 0.5]], { color: C.green, width: 0, fill: fr > 0.9 ? C.green : fr > 0.7 ? C.yellow : C.red });
    P.tag(x0 + w + 0.05, y0 - 0.41, `${nok}/${X.length} agree`, { size: 10 });
    return nok;
  }
  function draw() {
    const ys = [...labels.values()];
    if (!ys.includes(1) || !ys.includes(-1)) { A.clear(); B.clear(); ui.readout.textContent = 'label at least one sample of each class'; return; }
    const s2 = 2 * sg.get() ** 2, K = X.map((a) => X.map((b) => Math.exp(-d2(a, b) / s2)));
    const { W, L } = laplacian(kn.get());
    const gA = 10 ** lga.get(), gI = 10 ** lgi.get();
    const okA = panel(A, lapsvm(K, L, gA, 0), 'supervised (γ_I = 0)', null);
    const okB = panel(B, lapsvm(K, L, gA, gI), 'Laplacian SVM', W);
    ui.readout.textContent = `${labels.size} labeled, ${X.length - labels.size} unlabeled samples`;
  }
  const dsel = select(ui.controls, 'data', [['clock', '"clock" (slide)'], ['moons', 'two moons']], 'clock', (v) => { makeData(v); draw(); });
  dsel.set('clock');
  const lga = slider(ui.controls, 'log₁₀ γ_A', { min: -4, max: 1, step: 0.1, value: -2 }, draw);
  const lgi = slider(ui.controls, 'log₁₀ γ_I', { min: -3, max: 2, step: 0.1, value: 0 }, draw);
  const kn = slider(ui.controls, 'k neighbors', { min: 1, max: 15, step: 1, value: 5, format: (v) => v.toFixed(0) }, draw);
  const sg = slider(ui.controls, 'kernel width σ', { min: 0.2, max: 2, step: 0.05, value: 0.8 }, draw);
  const cls = select(ui.controls, 'label as', [['1', '+1 (blue)'], ['-1', '−1 (orange)']], '1');
  cls.set('1');
  button(ui.controls, 'Reset labels', () => { makeData(dsel.get()); draw(); });
  const click = (x, y) => {
    let best = -1, bd = 0.3;
    X.forEach((p, i) => { const d = Math.hypot(p[0] - x, p[1] - y); if (d < bd) { bd = d; best = i; } });
    if (best < 0) return;
    if (labels.has(best)) labels.delete(best); else labels.set(best, +cls.get());
    draw();
  };
  A.onClick(click); B.onClick(click);
  makeData('clock');
  draw();
}
