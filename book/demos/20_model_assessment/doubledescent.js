// Double descent (Geek Break "Double descent (1/2)", "(2/2)"): m = 20 samples, d = 2000 Gaussian features x_j ~ N(0, 1/j),
// true θ: 1 for j ≤ 3, 0.5 else (scaled to signal variance 1), noise σ = 0.3. Model: linear regression on the first p
// features, minimum-norm least squares (pseudo-inverse) for p ≥ m. Expected test error = (bias)² + variance + σ².
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, la, fmt, column, bars } = PR;
  const ui = layout(el, {
    title: 'Test error over the number of parameters p (log scale)',
    caption: 'Black: expected test error, orange: (bias)², blue: variance, gray dashed: noise σ² = 0.09, averaged over R ' +
      'training sets of m = 20 samples. The peak at the interpolation threshold p = m = 20 leaves the plot (values clipped at 3). ' +
      'Rings: the classical minimum (p < m) and the best model beyond the threshold (p > m). Right: the three test errors compared.',
  });
  const P = new Plot(ui.stage, { width: 460, height: 300, xlim: [-0.05, 3.35], ylim: [0, 3], xlabel: '#parameters p', ylabel: 'test error' });
  const col = column(ui.stage);
  const cmp = bars(col, { width: 300, height: 220, ylabel: 'expected test error', ymax: 1.5 });
  const Rs = slider(ui.controls, 'training sets R', { min: 20, max: 400, step: 20, value: 100, format: (v) => v.toFixed(0) }, () => {});
  let seed = 0, res = [];
  button(ui.controls, 'Run simulation', run);
  const m = 20, d = 2000, sig = 0.3;
  const PS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 17, 18, 19, 20, 21, 22, 23, 25, 28, 32, 40, 50, 65, 80, 100, 130, 170, 220, 300, 400, 600, 800, 1100, 1500, 2000];
  const th0 = Array.from({ length: d }, (_, j) => (j < 3 ? 1 : 0.5));
  const scale = Math.sqrt(th0.reduce((s, t, j) => s + t * t / (j + 1), 0)), th = th0.map((t) => t / scale);
  const tail = new Float64Array(d + 1);                      // tail[p] = Σ_{j > p} θ_j² / j  (bias of the left-out features)
  for (let j = d - 1; j >= 0; j--) tail[j] = tail[j + 1] + th[j] * th[j] / (j + 1);
  function run() {
    const R = Rs.get(), r = rng(7 + seed++);
    const sumErr = new Float64Array(PS.length), sumTh = PS.map((p) => new Float64Array(p));
    for (let rep = 0; rep < R; rep++) {
      const X = Array.from({ length: m }, () => Float64Array.from({ length: d }, (_, j) => r.normal() / Math.sqrt(j + 1)));
      const y = X.map((x) => x.reduce((s, v, j) => s + v * th[j], 0) + sig * r.normal());
      const G = Array.from({ length: m }, () => new Float64Array(m)); let done = 0;   // G = X_p X_pᵀ, built incrementally
      PS.forEach((p, k) => {
        let est;
        if (p < m) {
          const A = Array.from({ length: p }, (_, a) => Array.from({ length: p }, (_, b) => X.reduce((s, x) => s + x[a] * x[b], 0)));
          est = la.solve(A, Array.from({ length: p }, (_, a) => X.reduce((s, x, i) => s + x[a] * y[i], 0)));
        } else {
          for (let j = done; j < p; j++) for (let a = 0; a < m; a++) { const xa = X[a][j]; for (let b = 0; b < m; b++) G[a][b] += xa * X[b][j]; }
          done = p;
          const al = la.solve(G.map((row) => Array.from(row)), y);
          est = Array.from({ length: p }, (_, j) => X.reduce((s, x, i) => s + x[j] * al[i], 0));
        }
        let e = tail[p];
        for (let j = 0; j < p; j++) { e += (est[j] - th[j]) ** 2 / (j + 1); sumTh[k][j] += est[j]; }
        sumErr[k] += e;
      });
    }
    res = PS.map((p, k) => {
      let b2 = tail[p]; for (let j = 0; j < p; j++) b2 += (sumTh[k][j] / R - th[j]) ** 2 / (j + 1);
      const tot = sumErr[k] / R + sig * sig;
      return { p, tot, b2, v: tot - b2 - sig * sig };
    });
    res.R = R;
    draw();
  }
  function draw() {
    P.clear().axes({ xticks: [], yticks: [0, 0.5, 1, 1.5, 2, 2.5, 3] });
    for (const t of [1, 3, 20, 100, 1000]) P.text(Math.log10(t), 0, String(t), { size: 10, align: 'center', baseline: 'top', color: C.gray });
    const lx = (p) => Math.log10(p), cl = (v) => Math.min(3, Math.max(0, v));
    P.line([[-0.05, sig * sig], [3.35, sig * sig]], { color: C.gray, width: 1.5, dash: [5, 4] });
    P.line([[lx(m), 0], [lx(m), 3]], { color: C.lightgray, width: 1 });
    P.line(res.filter((q) => q.p !== m).map((q) => [lx(q.p), cl(q.b2)]), { color: C.orange, width: 2 });   // mean of the exploding estimates at p = m is unstable
    P.line(res.map((q) => [lx(q.p), cl(q.v)]), { color: C.base, width: 2 });
    P.line(res.map((q) => [lx(q.p), cl(q.tot)]), { color: C.black, width: 2.5 });
    res.forEach((q) => P.point(lx(q.p), cl(q.tot), { color: C.black, r: 2.5 }));
    const under = res.filter((q) => q.p < m), over = res.filter((q) => q.p > m), at = res.find((q) => q.p === m);
    const b1 = under.reduce((a, q) => (q.tot < a.tot ? q : a)), b2 = over.reduce((a, q) => (q.tot < a.tot ? q : a));
    P.point(lx(b1.p), b1.tot, { color: C.black, r: 3, ring: C.green }).point(lx(b2.p), b2.tot, { color: C.black, r: 3, ring: C.green });
    P.tag(lx(b1.p), b1.tot + 0.15, `p = ${b1.p}: ${fmt(b1.tot, 3)}`, { align: 'center', baseline: 'bottom', size: 10, color: C.darkgreen });
    P.tag(lx(b2.p), b2.tot + 0.15, `p = ${b2.p}: ${fmt(b2.tot, 3)}`, { align: 'center', baseline: 'bottom', size: 10, color: C.darkgreen });
    P.tag(lx(m) + 0.25, 2.9, `p = m = 20: ${fmt(at.tot, 3)} (variance ${fmt(at.v, 3)})`, { baseline: 'top', size: 10 });
    cmp.update([{ label: 'classical min', sub: `p = ${b1.p}`, value: b1.tot, color: C.green, highlight: b1.tot <= b2.tot },
      { label: 'threshold', sub: 'p = m = 20', value: at.tot, color: C.red },
      { label: 'beyond', sub: `p = ${b2.p}`, value: b2.tot, color: C.green, highlight: b2.tot < b1.tot }]);
    ui.readout.textContent = `averaged over R = ${res.R} training sets`;
  }
  run();
}
