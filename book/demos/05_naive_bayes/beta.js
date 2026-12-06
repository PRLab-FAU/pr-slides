// The Bayesian view of Laplace smoothing (Geek Break "Zero counts (3/3)"): with a Beta(a, a) prior the posterior of
// theta = p(x_i = 1|y) after n occurrences in m mails is Beta(n + a, m - n + a). For a = 1 (uniform prior) its mode is
// the ML estimate n/m and its mean the Laplace estimate (n + 1)/(m + 2).
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha, bars, column } = PR;
  const ui = layout(el, {
    title: 'Posterior of θ = p(xᵢ = 1 | y): mode = ML, mean = Laplace',
    caption: 'Blue: posterior density Beta(n + a, m − n + a); gray dashed: prior Beta(a, a). Vertical lines: mode ' +
      '(black) and mean (orange) of the posterior. a = 1 is the uniform prior of the slide. Right: the three estimates ' +
      'of θ side by side -- the ML estimate n/m, the posterior mean (n + a)/(m + 2a) and the Laplace estimate (n + 1)/(m + 2).',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 300, xlim: [0, 1], ylim: [0, 12], xlabel: 'θ', ylabel: 'density' });
  const est = bars(column(ui.stage), { width: 300, height: 200, ylabel: 'estimate of θ', ymax: 1.1 });
  const m = slider(ui.controls, 'mails m', { min: 1, max: 60, step: 1, value: 10 }, draw);
  const n = slider(ui.controls, 'occurrences n', { min: 0, max: 60, step: 1, value: 0 }, draw);
  const a = slider(ui.controls, 'prior a (= b)', { min: 0.5, max: 10, step: 0.5, value: 1 }, draw);
  // log Gamma (Lanczos)
  const G = [676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  function lgamma(z) {
    if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
    z -= 1; let x = 0.99999999999980993;
    for (let i = 0; i < 8; i++) x += G[i] / (z + i + 1);
    const t = z + 7.5;
    return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
  }
  const beta = (A, B) => (t) => (t <= 0 || t >= 1) ? NaN : Math.exp(lgamma(A + B) - lgamma(A) - lgamma(B) + (A - 1) * Math.log(t) + (B - 1) * Math.log(1 - t));
  function draw() {
    const M = m.get(); if (n.get() > M) n.set(M);
    const N = n.get(), A = a.get(), pa = N + A, pb = M - N + A;
    const f = beta(pa, pb), grid = PR.linspace(0.001, 0.999, 400), top = Math.max(...grid.map(f).filter(isFinite));
    plot.setLimits([0, 1], [0, Math.min(Math.max(1.4 * top, 2), 70)]);
    const H = plot.ylim[1], fc = (t) => Math.min(f(t), H), pc = (t) => Math.min(beta(A, A)(t), H);
    plot.clear(); plot.axes();
    plot.line([[0, 0], ...grid.map((t) => [t, fc(t)]), [1, 0]], { color: C.base, width: 0, fill: alpha(C.base, 0.15) });
    plot.fn(pc, { color: C.gray, width: 1.5, dash: [5, 4], domain: [0.001, 0.999] });
    plot.fn(fc, { color: C.base, width: 2.5, domain: [0.001, 0.999] });
    const mean = pa / (pa + pb);
    const mode = pa >= 1 && pb >= 1 ? (pa + pb > 2 ? (pa - 1) / (pa + pb - 2) : 0.5) : (pa < pb ? 0 : 1);
    plot.line([[mode, 0], [mode, 0.82 * H]], { color: C.black, width: 1.5 });
    plot.text(mode, 0.84 * H, `mode ${fmt(mode, 3)}`, { size: 11, align: mode < 0.1 ? 'left' : mode > 0.9 ? 'right' : 'center', baseline: 'bottom' });
    plot.line([[mean, 0], [mean, 0.74 * H]], { color: C.orange, width: 2, dash: [5, 3] });
    plot.text(mean, 0.76 * H, `mean ${fmt(mean, 3)}`, { size: 11, align: mean > 0.85 ? 'right' : 'left', baseline: 'bottom', color: C.orange });
    est.update([
      { label: 'ML n/m', value: N / M, color: C.black, sub: 'mode (a = 1)' },
      { label: 'post. mean', value: mean, color: C.orange, sub: '(n + a)/(m + 2a)', highlight: true },
      { label: 'Laplace', value: (N + 1) / (M + 2), color: C.base, sub: '(n + 1)/(m + 2)' },
    ]);
    plot.tag(1, H, `posterior Beta(${fmt(pa)}, ${fmt(pb)})`, { align: 'right', baseline: 'top', color: C.base });
    ui.readout.textContent = '';
  }
  draw();
}
