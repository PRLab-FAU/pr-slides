// ML estimation of mean vector and covariance matrix of a 2-D Gaussian
// (slides: "ML Estimation: Example" and its continuations).
// mu_hat = sample mean, Sigma_hat = (1/m) sum (x_i - mu_hat)(x_i - mu_hat)^T; a candidate mean shows L(mu) <= L(mu_hat).
export function mount(el, PR) {
  const { C, Plot, layout, button, checkbox, rng, la, fmt, gauss2Pdf, trace, column } = PR;
  const ui = layout(el, {
    title: 'Maximum likelihood estimate of a Gaussian',
    caption: 'Dots: training samples x₁,…,x_m (drag them, click to add). Blue cross and ellipses: ML mean μ̂ and the 1σ / 2σ ' +
      'ellipses of Σ̂ (factor 1/m). Gray dashed: contours of L as a function of the mean (Σ̂ fixed). ' +
      'Red +: a candidate mean you can drag -- its log-likelihood is never larger than at μ̂. Right: L(μ, Σ̂) along the line ' +
      'from μ̂ (s = 0) through the candidate (s = 1): a parabola with its maximum at μ̂.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 360, xlim: [-3, 5], ylim: [-3, 4], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const tr = trace(col, { width: 300, height: 240, xlabel: 's  (μ = μ̂ + s·(candidate − μ̂))', ylabel: 'L(μ, Σ̂)' });
  let X = [], cand = [-1, 2.5];
  function newData(seed) {
    const r = rng(seed);
    X = Array.from({ length: 25 }, () => r.gauss2([1, 0.5], [[1, 0.6], [0.6, 0.8]]));
    registerDrag();
  }
  function registerDrag() {
    plot.draggables = [];
    plot.draggable(() => cand, (x, y) => { cand = [x, y]; });
    X.forEach((p) => plot.draggable(() => p, (x, y) => { p[0] = x; p[1] = y; }));
  }
  const unb = checkbox(ui.controls, 'also show unbiased 1/(m−1) ellipse', false, draw);
  let seed = 3;
  button(ui.controls, 'New sample', () => { newData(++seed); draw(); });
  button(ui.controls, 'Clear', () => { X = []; registerDrag(); draw(); });
  plot.onDrag(draw);
  plot.onClick((x, y) => { X.push([x, y]); registerDrag(); draw(); });

  const L = (mu, S) => X.reduce((s, x) => s + Math.log(gauss2Pdf(x, mu, S)), 0);
  function draw() {
    plot.clear(); plot.axes();
    const m = X.length;
    X.forEach((p) => plot.point(p[0], p[1], { color: C.base }));
    plot.point(cand[0], cand[1], { color: C.red, shape: '+', r: 8, label: 'candidate μ' });
    if (m < 2) { tr.update([]); ui.readout.textContent = `m = ${m}: at least two samples are needed for a covariance estimate.`; return; }
    const mu = la.mean(X), S0 = la.cov(X, mu);
    const S = [[S0[0][0] + 1e-6, S0[0][1]], [S0[1][0], S0[1][1] + 1e-6]];   // tiny ridge: collinear samples
    for (const k of [0.5, 1, 1.5]) plot.ellipse(mu, S.map((r) => r.map((v) => v / m)), k * 2, { color: C.gray, width: 1, dash: [4, 4] });
    plot.ellipse(mu, S, 1, { color: C.blue, width: 2.5 });
    plot.ellipse(mu, S, 2, { color: C.blue, width: 1.5, dash: [6, 4] });
    if (unb.get()) plot.ellipse(mu, S.map((r) => r.map((v) => v * m / (m - 1))), 1, { color: C.orange, width: 1.5, dash: [3, 3] });
    plot.point(mu[0], mu[1], { color: C.blue, shape: 'x', r: 7, label: 'μ̂' });
    const Lhat = L(mu, S), Lc = L(cand, S);
    plot.tag(plot.xlim[0], plot.ylim[1], `m = ${m}, Σ̂ = [[${fmt(S0[0][0], 2)}, ${fmt(S0[0][1], 2)}], [${fmt(S0[1][0], 2)}, ${fmt(S0[1][1], 2)}]]`, { baseline: 'top', size: 11 });
    // L along the line μ̂ + s (candidate − μ̂)
    const pts = [];
    for (let s = -1.5; s <= 1.5001; s += 0.05) pts.push([s, L([mu[0] + s * (cand[0] - mu[0]), mu[1] + s * (cand[1] - mu[1])], S)]);
    const lo = Math.min(...pts.map((q) => q[1])), span = Math.max(Lhat - lo, 1);
    tr.update([{ points: pts, color: C.gray }], { xlim: [-1.5, 1.5], ylim: [lo, Lhat + span * 0.3] });
    tr.plot.line([[0, lo], [0, Lhat]], { color: C.blue, width: 1, dash: [3, 3] });
    tr.plot.point(0, Lhat, { color: C.blue, shape: 'x', r: 6 });
    tr.plot.point(1, Lc, { color: C.red, shape: '+', r: 7 });
    tr.plot.tag(-1.45, Lhat + span * 0.3, `L(μ̂) = ${fmt(Lhat, 4)}`, { baseline: 'top', size: 10, color: C.blue });
    tr.plot.tag(1.45, Lhat + span * 0.3, `L(cand.) = ${fmt(Lc, 4)}`, { align: 'right', baseline: 'top', size: 10, color: C.red });
    ui.readout.textContent = `μ̂ = (${fmt(mu[0])}, ${fmt(mu[1])}),  L(μ̂, Σ̂) ≥ L(candidate, Σ̂)`;
  }
  newData(seed); draw();
}
