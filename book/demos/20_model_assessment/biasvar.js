// Bias and variance for regression (slides "Bias and Variance (cont.)", "Bias and Variance for Regression", Geek Break
// "Bias² + variance", "Bias and Variance for Regression (cont.)"): F(x) = sin(2πx), m = 10 equally spaced samples,
// noise σ, least-squares polynomials. Expected test error = (bias)² + variance + σ², averaged over x in [0, 1].
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, la, fmt, alpha, bars } = PR;
  const ui = layout(el, {
    title: 'Polynomial fits on many training sets',
    caption: 'Left: true F(x) = sin(2πx) (black), the fits g(x; D_k) of 20 training sets (light blue; dots: the samples of one ' +
      'set), and their mean E_D{g} (dark blue). Right: (bias)² (blue), variance (orange), noise σ² (gray, dashed) and their sum, ' +
      'the expected test error (black) -- computed exactly over all training sets; ringed: the current degree. Below: the ' +
      'expected test error of the current and of the best degree, split into (bias)², variance and σ².',
  });
  const L = new Plot(ui.stage, { width: 360, height: 300, xlim: [0, 1], ylim: [-2, 2], xlabel: 'x', ylabel: 'y' });
  const R = new Plot(ui.stage, { width: 340, height: 300, xlim: [-0.3, 9.3], ylim: [0, 0.8], xlabel: 'polynomial degree', ylabel: 'error' });
  const dec = bars(ui.stage, { width: 420, height: 180, ylabel: 'expected test error' });
  const deg = slider(ui.controls, 'degree', { min: 0, max: 9, step: 1, value: 3, format: (v) => v.toFixed(0) }, draw);
  const sig = slider(ui.controls, 'noise σ', { min: 0.05, max: 0.6, step: 0.05, value: 0.3 }, () => { curves(); draw(); });
  let seed = 1;
  button(ui.controls, 'New training sets', () => { seed++; draw(); });
  const m = 10, xs = Array.from({ length: m }, (_, i) => i / (m - 1)), G = 101, xg = Array.from({ length: G }, (_, i) => i / (G - 1));
  const F = (x) => Math.sin(2 * Math.PI * x);
  // Legendre basis in u = 2x - 1 (well conditioned)
  const basis = (x, d) => { const u = 2 * x - 1, P = [1, u]; for (let k = 2; k <= d; k++) P.push(((2 * k - 1) * u * P[k - 1] - (k - 1) * P[k - 2]) / k); return P.slice(0, d + 1); };
  // linear smoother: g(x_g) = Σ_j S[g][j] y_j for every degree
  const S = [];
  for (let d = 0; d <= 9; d++) {
    const V = xs.map((x) => basis(x, d)), Vt = la.T(V), Pinv = la.inv(la.matmul(Vt, V)), B = la.matmul(Pinv, Vt);
    S.push(xg.map((x) => la.matvec(la.T(B), basis(x, d))));
  }
  let stats = [];
  function curves() {
    const s2 = sig.get() ** 2, Fs = xs.map(F);
    stats = S.map((Sd) => {
      let b2 = 0, v = 0;
      Sd.forEach((row, g) => { b2 += (la.dot(row, Fs) - F(xg[g])) ** 2; v += s2 * la.dot(row, row); });
      return [b2 / G, v / G, s2];
    });
  }
  function draw() {
    const d = Math.round(deg.get()), r = rng(seed), Sd = S[d], s = sig.get();
    L.clear().axes();
    let first = null;
    for (let k = 0; k < 20; k++) {
      const y = xs.map((x) => F(x) + s * r.normal());
      if (!first) first = y;
      L.line(Sd.map((row, g) => [xg[g], Math.max(-2, Math.min(2, la.dot(row, y)))]), { color: alpha(C.light, .6), width: 1.2 });
    }
    L.fn(F, { color: C.black, width: 2 });
    L.line(Sd.map((row, g) => [xg[g], la.dot(row, xs.map(F))]), { color: C.blue, width: 2.5 });
    xs.forEach((x, i) => L.point(x, first[i], { color: C.base, r: 4 }));
    R.clear().axes({ xticks: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] });
    const pts = (f) => stats.map((q, k) => [k, Math.min(0.8, f(q))]);
    R.line(pts((q) => q[2]), { color: C.gray, width: 1.5, dash: [5, 4] });
    R.line(pts((q) => q[0]), { color: C.base, width: 2 });
    R.line(pts((q) => q[1]), { color: C.orange, width: 2 });
    R.line(pts((q) => q[0] + q[1] + q[2]), { color: C.black, width: 2.5 });
    stats.forEach((q, k) => R.point(k, Math.min(0.8, q[0] + q[1] + q[2]), { color: C.black, r: k === d ? 6 : 3, ring: k === d ? C.red : null }));
    const tot = stats.map((q) => q[0] + q[1] + q[2]), best = tot.indexOf(Math.min(...tot));
    const item = (k, label) => { const [bb, vv, nn] = stats[k]; return { label, parts: [[bb, C.base], [vv, C.orange], [nn, C.gray]], sub: `(bias)² ${bb.toFixed(3)}, var ${vv.toFixed(3)}, σ² ${nn.toFixed(3)}`, highlight: k === best }; };
    dec.update([item(d, `degree ${d} (current)`), item(best, `degree ${best} (best)`)]);
    ui.readout.textContent = '';
  }
  curves(); draw();
}
