// Feature transforms (slides "Feature Transforms", "Feature Transforms (cont.)"): a linear SVM trained on φ(x)
// draws a non-linear boundary in the input space. 1-D data with φ(x) = (x, x²), the disk with φ(x) = (x₁², x₂²) and the
// shifted disk, which needs the extra linear feature x₂.
export function mount(el, PR) {
  const { C, Plot, layout, select, button, rng, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Lift the data, then separate them by a hyperplane',
    caption: 'Blue dots: class +1, orange squares: class −1. Left: input space with the decision regions of a linear SVM ' +
      '(C = 100) trained on the transformed features φ(x); black rings mark the support vectors, red rings training errors. Right: the transformed samples φ(x) ' +
      'and the separating line (for three features only the first two are drawn). Click into the left plot to add a sample.',
  });
  const L = new Plot(ui.stage, { width: 320, height: 300, xlim: [-3, 3], ylim: [-3, 3], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const R = new Plot(ui.stage, { width: 320, height: 300, xlim: [-1, 9], ylim: [-1, 9], xlabel: 'φ₁', ylabel: 'φ₂' });
  const MAPS = {
    1: { id: [(x) => [x[0]], 'φ(x) = x'], sq: [(x) => [x[0] * x[0]], 'φ(x) = x²'], sqlin: [(x) => [x[0], x[0] * x[0]], 'φ(x) = (x, x²)'] },
    2: { id: [(x) => [x[0], x[1]], 'φ(x) = (x₁, x₂)'], sq: [(x) => [x[0] * x[0], x[1] * x[1]], 'φ(x) = (x₁², x₂²)'],
      sqlin: [(x) => [x[0] * x[0], x[1] * x[1], x[1]], 'φ(x) = (x₁², x₂², x₂)'] },
  };
  let data = [], dim = 2, model = null;
  function makeData(kind) {
    const r = rng(kind === 'shifted' ? 5 : 3), out = [];
    if (kind === '1d') {
      for (let i = 0; i < 8; i++) out.push([r.uniform(-0.9, 0.9), 0, 1]);
      for (let i = 0; i < 8; i++) out.push([(r() < 0.5 ? -1 : 1) * r.uniform(1.4, 2.7), 0, -1]);
      dim = 1;
    } else {
      const cy = kind === 'shifted' ? 1 : 0;
      for (let i = 0; i < 14; i++) { const a = 2 * Math.PI * r(), rad = 0.9 * Math.sqrt(r()); out.push([rad * Math.cos(a), cy + rad * Math.sin(a), 1]); }
      for (let i = 0; i < 20; i++) { const a = 2 * Math.PI * r(), rad = r.uniform(1.4, 2.1); out.push([rad * Math.cos(a), cy + rad * Math.sin(a), -1]); }
      dim = 2;
    }
    data = out.filter((p) => Math.abs(p[0]) < 3 && Math.abs(p[1]) < 3);
  }
  // SMO for max Σλ − ½ λᵀQλ, 0 ≤ λ ≤ C, Σ yλ = 0 with Q_ij = y_i y_j k_ij (LIBSVM working-set selection); returns {a, b}
  function smo(Q, y, Cb, eps = 1e-5, maxIt = 20000) {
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
  function train() {
    const phi = MAPS[dim][mapSel.get()][0], Z = data.map(phi), y = data.map((p) => p[2]);
    model = null;
    if (new Set(y).size < 2) return;
    const Q = Z.map((zi, i) => Z.map((zj, j) => y[i] * y[j] * zi.reduce((s, v, k) => s + v * zj[k], 0)));
    const { a, b } = smo(Q, y, 100);
    const w = Z[0].map((_, k) => Z.reduce((s, z, i) => s + a[i] * y[i] * z[k], 0));
    model = { w, b, a, Z, phi };
  }
  const f = (x) => model.w.reduce((s, wk, k) => s + wk * model.phi(x)[k], model.b);
  function draw() {
    train();
    const D = model ? model.w.length : 0;
    L.clear();
    if (model) {
      L.field((u, v) => (f([u, v]) > 0 ? alpha(C.base, .18) : alpha(C.orange, .18)), 5);
      L.contour((u, v) => f([u, v]), 0, { color: C.black, width: 2.5, n: 90 });
    }
    L.axes({ origin: true });
    const wrong = data.map((p) => !!model && p[2] * f(p) <= 0);
    data.forEach((p, i) => L.point(p[0], p[1], { color: p[2] > 0 ? C.base : C.orange, shape: p[2] > 0 ? 'o' : 's', ring: wrong[i] ? C.red : model && model.a[i] > 1e-6 ? C.black : null }));
    R.clear();
    if (model) {
      const Z = model.Z, two = D >= 2;
      const xs = Z.map((z) => z[0]), ys = Z.map((z) => (two ? z[1] : 0));
      const pad = (a, b) => { const d = Math.max(b - a, 1) * 0.12; return [a - d, b + d]; };
      const yr = two ? pad(Math.min(...ys), Math.max(...ys)) : [-1, 1];
      R.setLimits(pad(Math.min(...xs), Math.max(...xs)), [yr[0], yr[1] + (yr[1] - yr[0]) * 0.15]);
      R.axes({ origin: true });
      if (D === 2) R.hyperplane(model.w, model.b, { color: C.black, width: 2.5 });
      if (D === 1 && Math.abs(model.w[0]) > 1e-9) R.line([[-model.b / model.w[0], -1], [-model.b / model.w[0], 1]], { color: C.black, width: 2.5 });
      Z.forEach((z, i) => R.point(z[0], two ? z[1] : 0, { color: data[i][2] > 0 ? C.base : C.orange, shape: data[i][2] > 0 ? 'o' : 's', r: 4, ring: wrong[i] ? C.red : null }));
      const err = wrong.filter(Boolean).length;
      R.tag(R.xlim[0], R.ylim[1], `D = ${D}: ` + (err ? `${err} training error${err > 1 ? 's' : ''}` : 'linearly separable'), { baseline: 'top', size: 11, color: err ? C.red : C.darkgreen });
      L.tag(L.xlim[0], L.ylim[0], `${model.a.filter((v) => v > 1e-6).length} support vectors`, { baseline: 'bottom', size: 10 });
      ui.readout.textContent = '';
    } else { R.axes(); ui.readout.textContent = 'add samples of both classes'; }
  }
  const dataSel = select(ui.controls, 'data', [['1d', '1-D: one class in the middle'], ['disk', '2-D: disk around the origin'], ['shifted', '2-D: shifted disk']], 'disk', (v) => { makeData(v); draw(); });
  const mapSel = select(ui.controls, 'feature map', [['id', 'identity (no transform)'], ['sq', 'squares'], ['sqlin', 'squares + linear term']], 'sq', draw);
  const cls = select(ui.controls, 'add class', [['1', '+1 (blue)'], ['-1', '−1 (orange)']], '1');
  dataSel.set('disk'); mapSel.set('sq'); cls.set('1');
  button(ui.controls, 'Reset data', () => { makeData(dataSel.get()); draw(); });
  L.onClick((x, y) => { data.push([x, dim === 1 ? 0 : y, +cls.get()]); draw(); });
  makeData('disk');
  draw();
}
