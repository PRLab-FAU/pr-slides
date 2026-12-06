// Fisher kernel (slides "Fisher Kernels", "Fisher Kernels (cont.)", "Fisher Kernels: Example"): model N(x; μ, σ²),
// score J(x) = −((x − μ)/σ², ((x − μ)² − σ²)/σ³), I = diag(1/σ², 2/σ²), kernel k(x, x') = J(x)ᵀ I⁻¹ J(x').
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha, gaussPdf } = PR;
  const ui = layout(el, {
    title: 'Fisher scores turn a generative model into features',
    caption: 'Blue dots: class +1, orange squares: class −1 (drag them along the axis). Gray: the model density N(x; μ, σ²), fitted ' +
      'without labels. Right: every sample mapped to its Fisher score J(x); the line is a linear SVM (C = 100) with the Fisher kernel ' +
      'J(x)ᵀ I⁻¹ J(x\'). Left shading: the resulting decision in the input space. Red rings: training errors.',
  });
  const L = new Plot(ui.stage, { width: 320, height: 280, xlim: [-3, 3], ylim: [-0.08, 0.6], xlabel: 'x' });
  const R = new Plot(ui.stage, { width: 320, height: 280, xlim: [-2.6, 2.6], ylim: [-4.6, 1.4], xlabel: 'J₁ = −(x−μ)/σ²', ylabel: 'J₂ = −((x−μ)²−σ²)/σ³' });
  const SLIDE = [[-0.6, 1], [-0.3, 1], [0.1, 1], [0.4, 1], [0.65, 1], [-2.3, -1], [-1.8, -1], [-1.6, -1], [1.7, -1], [2.1, -1]];
  let data = SLIDE.map((p) => [...p]);
  data.forEach((_, i) => L.draggable(() => [data[i][0], 0], (u) => { data[i][0] = u; draw(); }));
  const mu = slider(ui.controls, 'μ', { min: -1.5, max: 1.5, step: 0.05, value: 0 }, draw);
  const sg = slider(ui.controls, 'σ', { min: 0.4, max: 2.5, step: 0.05, value: 1 }, draw);
  button(ui.controls, 'Fit μ, σ to all samples (ML)', () => {
    const m = data.length, mm = data.reduce((s, p) => s + p[0], 0) / m;
    mu.set(Math.round(mm * 20) / 20); sg.set(Math.max(0.4, Math.round(Math.sqrt(data.reduce((s, p) => s + (p[0] - mm) ** 2, 0) / m) * 20) / 20)); draw();
  });
  button(ui.controls, 'Slide data, μ = 0, σ = 1', () => { data = SLIDE.map((p) => [...p]); mu.set(0); sg.set(1); draw(); });
  const J = (x) => { const m = mu.get(), s = sg.get(); return [-(x - m) / (s * s), -((x - m) ** 2 - s * s) / s ** 3]; };
  // linear SVM on z = I^(−1/2) J (then zᵀz' = Jᵀ I⁻¹ J'); simple SMO with C = 100
  function svm(Z, y, Cb = 100) {
    const m = y.length, a = new Array(m).fill(0), G = new Array(m).fill(-1);
    const Q = Z.map((zi, i) => Z.map((zj, j) => y[i] * y[j] * (zi[0] * zj[0] + zi[1] * zj[1])));
    for (let it = 0; it < 20000; it++) {
      let i = -1, j = -1, Gmax = -Infinity, Gmin = Infinity;
      for (let t = 0; t < m; t++) {
        const v = -y[t] * G[t], up = y[t] > 0 ? a[t] < Cb : a[t] > 0, low = y[t] > 0 ? a[t] > 0 : a[t] < Cb;
        if (up && v > Gmax) { Gmax = v; i = t; }
        if (low && v < Gmin) { Gmin = v; j = t; }
      }
      if (i < 0 || j < 0 || Gmax - Gmin < 1e-6) break;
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
    const w = [0, 1].map((k) => Z.reduce((acc, z, t) => acc + a[t] * y[t] * z[k], 0));
    return { w, b: -(nf ? s / nf : (isFinite(ub + lb) ? (ub + lb) / 2 : 0)) };
  }
  function draw() {
    const m = mu.get(), s = sg.get(), y = data.map((p) => p[1]);
    const scale = [s, s / Math.SQRT2];                       // I^(−1/2) = diag(σ, σ/√2)
    const Z = data.map((p) => J(p[0]).map((v, k) => v * scale[k]));
    const { w, b } = svm(Z, y);
    const wJ = [w[0] * scale[0], w[1] * scale[1]];           // decision f = wJᵀ J(x) + b
    const f = (x) => { const j = J(x); return wJ[0] * j[0] + wJ[1] * j[1] + b; };
    L.clear();
    L.field((u) => (f(u) > 0 ? alpha(C.base, .15) : alpha(C.orange, .15)), 4);
    L.axes({ yticks: [] });
    L.fn((x) => gaussPdf(x, m, s), { color: C.gray, width: 2 });
    const wrong = data.map((p) => p[1] * f(p[0]) <= 0), errs = wrong.filter(Boolean).length;
    data.forEach((p, i) => L.point(p[0], 0, { color: p[1] > 0 ? C.base : C.orange, shape: p[1] > 0 ? 'o' : 's', ring: wrong[i] ? C.red : null }));
    L.tag(L.xlim[0] + 0.1, L.ylim[1], `I = diag(${fmt(1 / s ** 2)}, ${fmt(2 / s ** 2)})`, { baseline: 'top', size: 10 });
    const pts = data.map((p) => J(p[0])), curve = [];
    for (let x = -3; x <= 3.0001; x += 0.05) curve.push(J(x));
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const xr = Math.max(1, ...xs.map(Math.abs)) * 1.15, y0 = Math.min(...ys), y1 = Math.max(...ys), pad = Math.max(0.5, (y1 - y0) * 0.12);
    R.setLimits([-xr, xr], [y0 - pad, y1 + pad + (y1 - y0 + 2 * pad) * 0.12]);
    R.clear().axes({ origin: true });
    R.line(curve, { color: C.lightgray, width: 1.5 });
    R.hyperplane(wJ, b, { color: C.black, width: 2.5 });
    pts.forEach((p, i) => R.point(p[0], p[1], { color: y[i] > 0 ? C.base : C.orange, shape: y[i] > 0 ? 'o' : 's', ring: wrong[i] ? C.red : null }));
    R.tag(R.xlim[1], R.ylim[1], errs ? `${errs} training error${errs > 1 ? 's' : ''}` : '0 training errors: separable', { align: 'right', baseline: 'top', size: 11, color: errs ? C.red : C.darkgreen });
    ui.readout.textContent = Math.abs(m) < 1e-9 && Math.abs(s - 1) < 1e-9 ? 'μ = 0, σ = 1:  k(x, x\') = x x\' + ½ (x² − 1)(x\'² − 1)' : '';
  }
  draw();
}
