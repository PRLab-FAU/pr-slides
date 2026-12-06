// The central limit theorem at work (slides "Basic Principle of ICA (cont.)", "The Central Limit Theorem at Work",
// Geek Break "Why kurtosis adds up (3/3)"): the normalized sum z_k = (s₁ + … + s_k)/√k of k independent copies of a
// non-Gaussian source looks more and more Gaussian; its cumulants are κ_j(z_k) = k^(1 − j/2) κ_j(s).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, rng, fmt, alpha, gaussPdf, column, trace } = PR;
  const ui = layout(el, {
    title: 'Mixing makes Gaussian: z_k = (s₁ + … + s_k) / √k',
    caption: 'Histogram of 20 000 samples of z_k (all with zero mean and unit variance); dashed: the standard normal. ' +
      'Right: the formula k^(1 − j/2) κ_j(s) over k for the skewness κ₃ (orange) and the kurtosis κ₄ (blue); squares: the ' +
      'sample values for the current k. Both go to 0, the value of the Gaussian.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 300, xlim: [-4, 4], ylim: [0, 0.8], xlabel: 'z_k', ylabel: 'density' });
  const col = column(ui.stage);
  const cum = trace(col, { width: 300, height: 220, xlabel: 'k', ylabel: 'cumulant' });
  const src = select(ui.controls, 'source s', [['u', 'uniform (κ₄ = −1.2)'], ['e', 'centred exponential (κ₃ = 2, κ₄ = 6)'], ['l', 'Laplace (κ₄ = 3)']], 'u', draw); src.set('u');
  const ks = slider(ui.controls, 'number of sources k', { min: 1, max: 12, step: 1, value: 1, format: (v) => v.toFixed(0) }, draw);
  const KAP = { u: [0, -1.2], e: [2, 6], l: [0, 3] };
  const s3 = Math.sqrt(3);
  const one = { u: (r) => r.uniform(-s3, s3), e: (r) => -Math.log(1 - r()) - 1, l: (r) => { const u = r() - 0.5; return -Math.sign(u) * Math.log(1 - 2 * Math.abs(u)) / Math.SQRT2; } };
  function draw() {
    const r = rng(5), k = ks.get(), t = src.get(), M = 20000, z = new Float64Array(M);
    for (let n = 0; n < M; n++) { let s = 0; for (let j = 0; j < k; j++) s += one[t](r); z[n] = s / Math.sqrt(k); }
    let m3 = 0, m4 = 0;
    for (const v of z) { m3 += v ** 3; m4 += v ** 4; }
    m3 /= M; m4 = m4 / M - 3;
    plot.clear().axes();
    const nb = 48, h = 8 / nb, cnt = new Array(nb).fill(0);
    for (const v of z) { const b = Math.floor((v + 4) / h); if (b >= 0 && b < nb) cnt[b]++; }
    cnt.forEach((n, b) => plot.line([[-4 + b * h, 0], [-4 + b * h, n / (M * h)], [-4 + (b + 1) * h, n / (M * h)], [-4 + (b + 1) * h, 0]],
      { color: C.base, width: 0, fill: alpha([C.base, C.orange, C.green][Math.min(2, k - 1)], .5) }));
    plot.fn((x) => gaussPdf(x, 0, 1), { color: C.black, width: 2, dash: [5, 4] });
    const [k3, k4] = KAP[t];
    // cumulants over k: formula curves and the sample values at the current k
    const K = Array.from({ length: 12 }, (_, i) => i + 1);
    const all = [k3, k4, m3, m4, 0], lo = Math.min(...all), hi = Math.max(...all), sp = Math.max(hi - lo, 1);
    cum.update([{ points: K.map((q) => [q, k4 / q]), color: C.base }, { points: K.map((q) => [q, k3 / Math.sqrt(q)]), color: C.orange }],
      { mark: k, xlim: [0.5, 12.5], ylim: [lo - 0.12 * sp, hi + 0.45 * sp] });
    cum.plot.line([[0.5, 0], [12.5, 0]], { color: C.gray, width: 1 });
    cum.plot.point(k, m4, { color: C.base, shape: 's', r: 4 }).point(k, m3, { color: C.orange, shape: 's', r: 4 });
    const yt = cum.plot.ylim[1];
    cum.plot.tag(12.4, yt, `κ₄ = ${fmt(m4, 2)} (formula ${fmt(k4 / k, 2)})`, { align: 'right', baseline: 'top', size: 10, color: C.base });
    cum.plot.tag(12.4, yt - 0.13 * (yt - cum.plot.ylim[0]), `κ₃ = ${fmt(m3, 2)} (formula ${fmt(k3 / Math.sqrt(k), 2)})`, { align: 'right', baseline: 'top', size: 10, color: C.orange });
    ui.readout.textContent = '';
  }
  draw();
}
