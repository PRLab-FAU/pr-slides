// An RBF-SVM is a sum of bumps (slide "Gaussian RBF Kernel: Intuition"): f(x) = Σ λ_i y_i e^(−(x_i − x)²/σ²) + α₀,
// trained by SMO on the slide's ten 1-D samples (σ² = 1, C = 10 gives 6 support vectors and α₀ = −0.32).
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Gaussian RBF SVM in 1-D: one bump per support vector',
    caption: 'Blue dots: class +1, orange squares: class −1; filled markers are support vectors, hollow ones are not. Thin curves: the ' +
      'bumps λ_i y_i k(x_i, x); thick: their sum plus α₀, the decision function f(x); dashed: the margins f = ±1; shading: sign of f. ' +
      'Drag the samples along the axis.',
  });
  const P = new Plot(ui.stage, { width: 460, height: 320, xlim: [-3.5, 3.5], ylim: [-2, 2.1], xlabel: 'x', ylabel: 'f(x)' });
  const SLIDE = [[-3, -1], [-2.4, -1], [-1.8, -1], [-0.6, 1], [0, 1], [0.5, 1], [1, 1], [1.9, -1], [2.5, -1], [3.2, -1]];
  let data = SLIDE.map((p) => [...p]), model = null;
  data.forEach((_, i) => P.draggable(() => [data[i][0], 0], (u) => { data[i][0] = u; draw(); }));
  const s2 = slider(ui.controls, 'σ²', { min: 0.1, max: 5, step: 0.05, value: 1 }, draw);
  const lc = slider(ui.controls, 'log₁₀ C', { min: -1, max: 3, step: 0.1, value: 1, format: (v) => `C = ${fmt(10 ** v)}` }, draw);
  button(ui.controls, 'Slide data', () => { data = SLIDE.map((p) => [...p]); s2.set(1); lc.set(1); draw(); });
  // SMO (LIBSVM working-set selection) for max Σλ − ½λᵀQλ, 0 ≤ λ ≤ C, Σ yλ = 0, Q_ij = y_i y_j k_ij
  function smo(Q, y, Cb, eps = 1e-6, maxIt = 50000) {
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
  function draw() {
    const sig2 = s2.get(), Cb = 10 ** lc.get(), y = data.map((p) => p[1]);
    const k = (u, v) => Math.exp(-((u - v) ** 2) / sig2);
    const Q = data.map((p, i) => data.map((q, j) => y[i] * y[j] * k(p[0], q[0])));
    const { a, b } = smo(Q, y, Cb);
    const sv = data.map((_, i) => a[i] > 1e-6);
    const f = (x) => data.reduce((s, p, i) => s + a[i] * y[i] * k(p[0], x), b);
    P.clear();
    P.field((u) => (f(u) > 0 ? alpha(C.base, .12) : alpha(C.orange, .12)), 4);
    P.axes({ origin: true, yticks: [-1, 1] });
    P.line([[-3.5, 1], [3.5, 1]], { color: C.gray, width: 1, dash: [5, 4] });
    P.line([[-3.5, -1], [3.5, -1]], { color: C.gray, width: 1, dash: [5, 4] });
    data.forEach((p, i) => { if (sv[i]) P.fn((x) => a[i] * y[i] * k(p[0], x), { color: y[i] > 0 ? C.base : C.orange, width: 1.2 }); });
    P.fn(f, { color: C.blue, width: 3 });
    const hw = 5 * (P.xlim[1] - P.xlim[0]) / (P.W - 2 * P.m), hh = 5 * (P.ylim[1] - P.ylim[0]) / (P.H - 2 * P.m);
    data.forEach((p, i) => {
      if (p[1] < 0 && !sv[i]) P.line([[p[0] - hw, -hh], [p[0] + hw, -hh], [p[0] + hw, hh], [p[0] - hw, hh], [p[0] - hw, -hh]], { color: C.orange, width: 2 });
      else P.point(p[0], 0, { color: p[1] > 0 ? C.base : C.orange, shape: p[1] > 0 ? (sv[i] ? 'o' : 'ring') : 's' });
    });
    const errs = data.filter((p) => p[1] * f(p[0]) <= 0).length;
    ui.readout.textContent = `σ² = ${fmt(sig2)}, C = ${fmt(Cb)}:  ${sv.filter(Boolean).length} support vectors, α₀ = ${fmt(b)}, ` +
      `training errors: ${errs};  λ_i y_i = ${data.map((_, i) => fmt(a[i] * y[i], 3)).join(', ')}`;
  }
  draw();
}
