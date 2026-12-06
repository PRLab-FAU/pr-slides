// EM for a 2-D Gaussian mixture, one E-step / M-step at a time
// (slides: "GMM -- Maximization", "GMM Parameter Estimation (cont.)", "EM for GMM in Action", "Drawbacks of EM").
// E-step: p_ik = p_k N(x_i|mu_k,Sigma_k) / p(x_i);  M-step: weighted means, covariances, p_k = mean responsibility.
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, button, select, checkbox, rng, fmt, trace, bars, column } = PR;
  const ui = layout(el, {
    title: 'EM for a Gaussian mixture model, step by step',
    caption: 'Left: samples coloured by their responsibilities (a mix of blue, orange, green, … in the proportions p_ik; ' +
      'gray = no E-step yet), the 1σ ellipses (solid) and 2σ ellipses (dashed) of the components, × = means. Click to add samples. ' +
      'Right, top: the log-likelihood L after every M-step -- it never goes down; gray dashed: the converged L of the earlier ' +
      'runs (other initializations). Right, bottom: the mixture weights p_k. Each Step is one half: E-step, then M-step.',
  });
  const plot = new Plot(ui.stage, { width: 400, height: 360, xlim: [-5, 5], ylim: [-4.5, 4.5], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const tr = trace(col, { width: 300, height: 200, xlabel: 'iteration', ylabel: 'log-likelihood L' });
  const wb = bars(col, { width: 300, height: 140, ylabel: 'weight p_k', ymax: 1, format: (v) => v.toFixed(2) });
  const RGB = CLASS.map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
  const mixColor = (w) => `rgb(${[0, 1, 2].map((c) => Math.round(w.reduce((s, wk, k) => s + wk * RGB[k][c], 0))).join(',')})`;

  let X = [], K = 3, done = false, mu, S, p, R = null, phase = 'E', it = 0, Lh = [], finals = [], dataSeed = 1, initSeed = 1;
  function newData() {
    const r = rng(dataSeed);
    X = [];
    for (let i = 0; i < 50; i++) X.push(r.gauss2([-2, -1.2], [[0.6, 0.3], [0.3, 0.5]]));
    for (let i = 0; i < 50; i++) X.push(r.gauss2([2, -1], [[0.4, -0.2], [-0.2, 0.9]]));
    for (let i = 0; i < 50; i++) X.push(r.gauss2([0.3, 2], [[1.2, 0], [0, 0.3]]));
  }
  // log N(x | m, S) for 2x2 S
  function logN(x, m, s) {
    const det = s[0][0] * s[1][1] - s[0][1] * s[1][0], d0 = x[0] - m[0], d1 = x[1] - m[1];
    const q = (s[1][1] * d0 * d0 - 2 * s[0][1] * d0 * d1 + s[0][0] * d1 * d1) / det;
    return -0.5 * q - Math.log(2 * Math.PI) - 0.5 * Math.log(det);
  }
  // E-step in the log domain (log-sum-exp); returns L at the current parameters
  function estep() {
    let L = 0;
    R = X.map((x) => {
      const a = mu.map((m, k) => Math.log(p[k]) + logN(x, m, S[k])), M = Math.max(...a);
      const e = a.map((v) => Math.exp(v - M)), s = e.reduce((u, v) => u + v, 0);
      L += M + Math.log(s);
      return e.map((v) => v / s);
    });
    return L;
  }
  const loglik = () => X.reduce((L, x) => {
    const a = mu.map((m, k) => Math.log(p[k]) + logN(x, m, S[k])), M = Math.max(...a);
    return L + M + Math.log(a.reduce((s, v) => s + Math.exp(v - M), 0));
  }, 0);
  function mstep() {
    const eps = floor.get() ? 0.02 : 1e-9;
    for (let k = 0; k < K; k++) {
      const n = R.reduce((s, r) => s + r[k], 0);
      if (n < 1e-8) continue;                                   // empty component: keep it
      const m = [0, 1].map((j) => X.reduce((s, x, i) => s + R[i][k] * x[j], 0) / n);
      const c = [[eps, 0], [0, eps]];
      X.forEach((x, i) => { const d = [x[0] - m[0], x[1] - m[1]]; for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) c[a][b] += R[i][k] * d[a] * d[b] / n; });
      mu[k] = m; S[k] = c; p[k] = n / X.length;
    }
  }
  function init() {
    const r = rng(initSeed), mode = initSel.get();
    K = +ks.get();
    if (mode === 'center' || !X.length) mu = Array.from({ length: K }, () => [r.uniform(-0.4, 0.4), r.uniform(-0.4, 0.4)]);
    else mu = Array.from({ length: K }, () => [...X[r.int(X.length)]]);
    S = mu.map(() => [[1, 0], [0, 1]]); p = mu.map(() => 1 / K);
    R = null; phase = 'E'; it = 0; done = false; Lh = X.length ? [loglik()] : [];
    draw();
  }
  function step() {
    if (X.length < K || done) return false;
    if (phase === 'E') { estep(); phase = 'M'; draw(); return true; }
    mstep(); it++; Lh.push(loglik()); phase = 'E'; draw();
    const n = Lh.length;
    if (n > 2 && Math.abs(Lh[n - 1] - Lh[n - 2]) < 1e-6 * Math.abs(Lh[n - 1])) { done = true; finals.push(Lh[n - 1]); estep(); phase = 'M'; draw(); return false; }
    return it < 300;
  }
  function draw() {
    plot.clear(); plot.axes();
    X.forEach((x, i) => plot.point(x[0], x[1], { color: R ? mixColor(R[i]) : C.gray, r: 3.5 }));
    if (mu) mu.forEach((m, k) => {
      plot.ellipse(m, S[k], 1, { color: CLASS[k], width: 2.5 });
      plot.ellipse(m, S[k], 2, { color: CLASS[k], width: 1.2, dash: [5, 4] });
      plot.point(m[0], m[1], { color: C.black, shape: 'x', r: 7 });
    });
    if (Lh.length) {
      const n = Math.max(10, Lh.length - 1), prev = finals.slice(-6);
      const all = [...Lh, ...prev], lo = Math.min(...all), hi = Math.max(...all), pad = Math.max(1, (hi - lo) * 0.08);
      tr.update([...prev.map((v) => ({ points: [[0, v], [n, v]], color: C.lightgray, dash: [4, 3] })), { values: Lh, color: C.blue }],
        { xlim: [0, n], ylim: [lo - pad, hi + pad * 3] });
      tr.plot.tag(tr.plot.xlim[1], tr.plot.ylim[1], `iteration ${it}, ${done ? 'converged' : 'next: ' + phase + '-step'}, L = ${fmt(Lh[Lh.length - 1], 5)}`,
        { align: 'right', baseline: 'top', size: 10, color: done ? C.darkgreen : C.black });
    } else tr.update([]);
    wb.update(p ? p.map((v, k) => ({ label: `p${'₁₂₃₄₅'[k]}`, value: v, color: CLASS[k] })) : []);
    ui.readout.textContent = finals.length > 1 ? `converged L of the runs: ${finals.slice(-5).map((v) => fmt(v, 5)).join(', ')}` : '';
  }
  const anim = PR.animator(step, 200);
  button(ui.controls, 'Step', () => { anim.stop(); step(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset', () => { anim.stop(); init(); });
  button(ui.controls, 'New initialization', () => { anim.stop(); initSeed++; init(); });
  const initSel = select(ui.controls, 'init', [['center', 'all means near the center'], ['samples', 'K random samples']], 'center', () => { anim.stop(); init(); });
  const ks = slider(ui.controls, 'K', { min: 1, max: 5, step: 1, value: 3, format: (v) => v.toFixed(0) }, () => { anim.stop(); finals = []; init(); });
  const floor = checkbox(ui.controls, 'variance floor (Σ_k + 0.02 I)', true);
  button(ui.controls, 'New data', () => { anim.stop(); dataSeed++; finals = []; newData(); init(); });
  button(ui.controls, 'Clear', () => { anim.stop(); X = []; finals = []; init(); });
  plot.onClick((x, y) => { anim.stop(); X.push([x, y]); init(); });
  newData(); init();
}
