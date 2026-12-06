// Kernel SVMs with soft margins (slides "Kernel SVMs with Soft Margins" and "(cont.)"): linear kernel, polynomial
// kernel ⟨x, x'⟩^p and Gaussian RBF kernel e^(−γ‖x − x'‖²), with the complexity parameter C.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, rng, fmt, alpha, trace, column } = PR;
  const ui = layout(el, {
    title: 'Soft-margin SVM with a kernel',
    caption: 'Blue dots: y = +1, orange squares: y = −1. Shaded: sign of f(x); solid: decision boundary f = 0; dashed: margins f = ±1; ' +
      'black rings: support vectors (λ_i > 0), red rings: misclassified training samples. Click to add a sample of the selected ' +
      'class. Right: number of support vectors (black) and training errors (red) for all C with this kernel; dashed: the current C.',
  });
  const P = new Plot(ui.stage, { width: 440, height: 380, xlim: [-3, 3], ylim: [-3, 3], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const tr = trace(col, { width: 300, height: 220, xlabel: 'log₁₀ C', ylabel: 'count' });
  let sweep = { key: '', sv: [], err: [] };
  const KERNELS = {
    linear: ['linear ⟨x, x\'⟩', (a, b) => a[0] * b[0] + a[1] * b[1]],
    poly: ['polynomial ⟨x, x\'⟩^p', (a, b) => (a[0] * b[0] + a[1] * b[1]) ** deg.get()],
    poly1: ['polynomial (⟨x, x\'⟩ + 1)^p', (a, b) => (a[0] * b[0] + a[1] * b[1] + 1) ** deg.get()],
    gauss: ['Gaussian e^(−γ‖x − x\'‖²)', (a, b) => Math.exp(-gam.get() * ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2))],
  };
  let data = [];
  function makeData(kind) {
    const r = rng(kind === 'blobs' ? 21 : kind === 'xor' ? 8 : 4); data = [];
    if (kind === 'blobs') {
      for (let i = 0; i < 18; i++) data.push([...r.gauss2([0.8, 0.7], [[0.7, 0.2], [0.2, 0.6]]), 1]);
      for (let i = 0; i < 18; i++) data.push([...r.gauss2([-0.8, -0.6], [[0.6, -0.1], [-0.1, 0.7]]), -1]);
    } else if (kind === 'xor') {
      for (let i = 0; i < 32; i++) { const s = [r() < 0.5 ? -1 : 1, r() < 0.5 ? -1 : 1]; data.push([s[0] * r.uniform(0.3, 2.4), s[1] * r.uniform(0.3, 2.4), s[0] * s[1]]); }
    } else {
      for (let i = 0; i < 16; i++) { const a = 2 * Math.PI * r(), rad = 1.2 * Math.sqrt(r()); data.push([0.3 + rad * Math.cos(a), rad * Math.sin(a), 1]); }
      for (let i = 0; i < 22; i++) { const a = 2 * Math.PI * r(), rad = r.uniform(1.3, 2.6); data.push([rad * Math.cos(a), rad * Math.sin(a), -1]); }
    }
    data = data.filter((p) => Math.abs(p[0]) < 3 && Math.abs(p[1]) < 3);
  }
  const ker = select(ui.controls, 'kernel', Object.entries(KERNELS).map(([k, v]) => [k, v[0]]), 'gauss', draw);
  const set = select(ui.controls, 'data', [['ring', 'one class surrounded'], ['blobs', 'two overlapping blobs'], ['xor', 'XOR']], 'ring', (v) => { makeData(v); draw(); });
  const lc = slider(ui.controls, 'log₁₀ C', { min: -1, max: 3, step: 0.1, value: 1, format: (v) => `C = ${fmt(10 ** v)}` }, draw);
  const deg = slider(ui.controls, 'p', { min: 1, max: 4, step: 1, value: 2, format: (v) => v.toFixed(0) }, draw);
  const gam = slider(ui.controls, 'γ = 1/σ²', { min: 0.02, max: 5, step: 0.02, value: 0.5 }, draw);
  const cls = select(ui.controls, 'add class', [['1', 'y = +1 (blue)'], ['-1', 'y = −1 (orange)']], '1');
  ker.set('gauss'); set.set('ring'); cls.set('1');
  button(ui.controls, 'Reset data', () => { makeData(set.get()); draw(); });
  P.onClick((x, y) => { data.push([x, y, +cls.get()]); draw(); });
  // SMO (LIBSVM working-set selection) for max Σλ − ½λᵀQλ, 0 ≤ λ ≤ C, Σ yλ = 0, Q_ij = y_i y_j k_ij
  function smo(Q, y, Cb, eps = 1e-4, maxIt = 30000) {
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
  // train once for kernel k and box bound Cb; returns the decision function and the counts
  function fit(k, y, Cb) {
    const Q = data.map((p, i) => data.map((q, j) => y[i] * y[j] * k(p, q)));
    const { a, b } = smo(Q, y, Cb);
    const sv = data.map((p, i) => (a[i] > 1e-6 ? i : -1)).filter((i) => i >= 0);
    const f = (x) => sv.reduce((s, i) => s + a[i] * y[i] * k(data[i], x), b);
    return { a, b, sv, f, errs: data.filter((p) => p[2] * f(p) <= 0).length };
  }
  function draw() {
    const k = KERNELS[ker.get()][1], y = data.map((p) => p[2]), Cb = 10 ** lc.get();
    P.clear();
    if (new Set(y).size < 2) { P.axes(); data.forEach((p) => P.point(p[0], p[1], { color: p[2] > 0 ? C.base : C.orange, shape: p[2] > 0 ? 'o' : 's' })); tr.update([]); ui.readout.textContent = 'add samples of both classes'; return; }
    const { a, b, sv, f, errs } = fit(k, y, Cb);
    P.field((u, v) => (f([u, v]) > 0 ? alpha(C.base, .2) : alpha(C.orange, .2)), 5);
    P.contour((u, v) => f([u, v]), 0, { color: C.black, width: 2.5, n: 70 });
    P.contour((u, v) => f([u, v]), 1, { color: C.black, width: 1, dash: [5, 4], n: 70 });
    P.contour((u, v) => f([u, v]), -1, { color: C.black, width: 1, dash: [5, 4], n: 70 });
    P.axes();
    data.forEach((p, i) => P.point(p[0], p[1], { color: p[2] > 0 ? C.base : C.orange, shape: p[2] > 0 ? 'o' : 's', ring: p[2] * f(p) <= 0 ? C.red : a[i] > 1e-6 ? C.black : null }));
    P.tag(P.xlim[0], P.ylim[1], `${sv.length} SVs, ${errs} errors (of ${data.length})`, { baseline: 'top', size: 11 });
    // sweep over C (only when kernel or data change)
    const key = [ker.get(), deg.get(), gam.get(), data.length, data.length ? data[data.length - 1].join() : ''].join('|');
    if (key !== sweep.key) {
      sweep = { key, sv: [], err: [] };
      for (let l = -1; l <= 3.001; l += 0.25) { const r = fit(k, y, 10 ** l); sweep.sv.push([l, r.sv.length]); sweep.err.push([l, r.errs]); }
    }
    tr.update([{ points: sweep.sv, color: C.black }, { points: sweep.err, color: C.red }], { mark: lc.get(), xlim: [-1, 3] });
    tr.plot.point(lc.get(), sv.length, { color: C.black, r: 4 });
    tr.plot.point(lc.get(), errs, { color: C.red, r: 4 });
    ui.readout.textContent = `α₀ = ${fmt(b)}`;
  }
  makeData('ring');
  draw();
}
