// Stable estimates (Geek Break "An idiot's model? (2/2)"): test error of the full Gaussian classifier vs. naive Bayes
// as a function of the number m of training samples per class. Setup of the slide: sigma_ij = 0.3^|i-j|,
// mu_0 - mu_1 = 0.4 (1, 0.3, 1, 0.3, ...), class-wise ML estimates; here R = 8 training sets, 2 x 1000 test samples.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, fmt, bars, column } = PR;
  const ui = layout(el, {
    title: 'Few samples: the wrong but simple model wins',
    caption: 'Orange: Gaussian classifier with full class-wise covariance matrices, blue: naive Bayes (diagonal). ' +
      'Gray dashed: Bayes error of the true model. Each point averages 8 training sets. Change d and press Run. Right: ' +
      'the parameters each model estimates per class, and the test errors at the latest m.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 320, xlim: [1.3, 3.7], ylim: [0.2, 0.52], xlabel: 'm (log scale)', ylabel: 'test error' });
  const col = column(ui.stage);
  const pb = bars(col, { width: 300, height: 150, ylabel: 'parameters per class' });
  const eb = bars(col, { width: 300, height: 190, ylabel: 'test error', ymax: 0.62, format: (v) => fmt(v, 3) });
  const dS = slider(ui.controls, 'dimension d', { min: 2, max: 30, step: 1, value: 20 }, () => { anim.stop(); setup(); draw(); });
  const MS = [25, 50, 100, 200, 500, 1000, 2000, 4000], R = 8, NT = 1000;
  let d, L, mu, test, res, idx, bayes;

  function chol(A) {                       // Cholesky factor (lower), null if not positive definite
    const n = A.length, Lc = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= Lc[i][k] * Lc[j][k];
      if (i === j) { if (s <= 1e-10) return null; Lc[i][i] = Math.sqrt(s); } else Lc[i][j] = s / Lc[j][j];
    }
    return Lc;
  }
  function fwd(Lc, b) { const n = b.length, y = new Float64Array(n); for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= Lc[i][k] * y[k]; y[i] = s / Lc[i][i]; } return y; }
  const Phi = (z) => { const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2), e = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-z * z / 2); return 0.5 * (1 + Math.sign(z) * e); };
  function gen(g, k, n) {
    const out = [];
    for (let s = 0; s < n; s++) { const z = Array.from({ length: d }, () => g.normal()); out.push(mu[k].map((m0, i) => { let v = m0; for (let j = 0; j <= i; j++) v += L[i][j] * z[j]; return v; })); }
    return out;
  }
  function setup() {
    d = dS.get();
    const S = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => Math.pow(0.3, Math.abs(i - j))));
    L = chol(S);
    const delta = Array.from({ length: d }, (_, i) => 0.4 * (i % 2 ? 0.3 : 1));
    mu = [delta.map((v) => v / 2), delta.map((v) => -v / 2)];
    const y = fwd(L, delta), D = Math.sqrt(y.reduce((s, v) => s + v * v, 0));
    bayes = Phi(-D / 2);                         // shared covariance: Bayes error Phi(-Delta/2)
    const g = rng(4242);
    test = [gen(g, 0, NT), gen(g, 1, NT)];
    res = []; idx = 0;
  }
  // class-wise ML fit; returns a log-density function or null (singular)
  function fit(X, full) {
    const m = X.length, mean = new Float64Array(d);
    for (const x of X) for (let i = 0; i < d; i++) mean[i] += x[i] / m;
    const S = Array.from({ length: d }, () => new Float64Array(d));
    for (const x of X) for (let i = 0; i < d; i++) { const a = x[i] - mean[i]; for (let j = 0; j <= i; j++) S[i][j] += a * (x[j] - mean[j]) / m; }
    for (let i = 0; i < d; i++) for (let j = 0; j < i; j++) S[j][i] = full ? S[i][j] : (S[i][j] = 0);
    const Lc = chol(S);
    if (!Lc) return null;
    let ld = 0; for (let i = 0; i < d; i++) ld += 2 * Math.log(Lc[i][i]);
    return (x) => { const y = fwd(Lc, x.map((v, i) => v - mean[i])); let q = 0; for (const v of y) q += v * v; return -0.5 * q - 0.5 * ld; };
  }
  function step() {
    if (idx >= MS.length) return false;
    const m = MS[idx], g = rng(100 + idx), e = [0, 0], ok = [0, 0];
    for (let r = 0; r < R; r++) {
      const X = [gen(g, 0, m), gen(g, 1, m)];
      [true, false].forEach((full, t) => {
        const f0 = fit(X[0], full), f1 = fit(X[1], full);
        if (!f0 || !f1) return;
        let err = 0;
        for (const x of test[0]) if (f0(x) < f1(x)) err++;
        for (const x of test[1]) if (f0(x) >= f1(x)) err++;
        e[t] += err / (2 * NT); ok[t]++;
      });
    }
    res.push({ m, full: ok[0] ? e[0] / ok[0] : null, nb: e[1] / ok[1] });
    idx++; draw();
    return idx < MS.length;
  }
  function draw() {
    plot.clear(); plot.axes({ xticks: [], grid: false });
    for (const m of MS) plot.text(Math.log10(m), plot.ylim[0], String(m), { size: 10, align: 'center', baseline: 'top', color: C.gray });
    plot.line([[1.3, bayes], [3.7, bayes]], { color: C.gray, width: 1.5, dash: [6, 4] });
    for (const [key, col] of [['full', C.orange], ['nb', C.base]]) {
      const pts = res.filter((r) => r[key] !== null).map((r) => [Math.log10(r.m), r[key]]);
      plot.line(pts, { color: col, width: 2.5 });
      pts.forEach((p) => plot.point(p[0], p[1], { color: col, r: 3.5, shape: key === 'full' ? 's' : 'o' }));
    }
    plot.tag(3.7, bayes, `Bayes error ${fmt(bayes)}`, { align: 'right', baseline: 'top', color: C.gray, size: 10 });
    const last = res[res.length - 1];
    const fullPar = d + d * (d + 1) / 2;
    pb.update([{ label: 'full', value: fullPar, color: C.orange }, { label: 'naive Bayes', value: 2 * d, color: C.base }]);
    eb.update([
      { label: 'full', value: last && last.full !== null ? last.full : 0, color: C.orange, sub: !last ? '' : last.full === null ? 'singular (m ≤ d)' : '' },
      { label: 'naive Bayes', value: last ? last.nb : 0, color: C.base },
      { label: 'Bayes', value: bayes, color: C.gray },
    ]);
    eb.plot.tag(3, 0.62, last ? `m = ${last.m}` : 'press Run', { align: 'right', baseline: 'top', size: 11 });
    ui.readout.textContent = '';
  }
  const anim = PR.animator(step, 60);
  button(ui.controls, 'Run', () => { anim.stop(); setup(); draw(); anim.start(); });
  button(ui.controls, 'Next m', () => { anim.stop(); step(); });
  setup(); draw(); anim.start();
}
