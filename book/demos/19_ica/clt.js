// The central limit theorem at work (slides "Basic Principle of ICA (cont.)", "The Central Limit Theorem at Work",
// Geek Break "Why kurtosis adds up (3/3)"): the normalized sum z_k = (s₁ + … + s_k)/√k of k independent copies of a
// non-Gaussian source looks more and more Gaussian; its cumulants are κ_j(z_k) = k^(1 − j/2) κ_j(s).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, rng, fmt, alpha, gaussPdf } = PR;
  const ui = layout(el, {
    title: 'Mixing makes Gaussian: z_k = (s₁ + … + s_k) / √k',
    caption: 'Histogram of 20 000 samples of z_k (all with zero mean and unit variance); dashed: the standard normal. ' +
      'Readout: sample skewness κ₃ and kurtosis κ₄ next to the formula k^(1 − j/2) κ_j(s).',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 300, xlim: [-4, 4], ylim: [0, 0.8], xlabel: 'z_k', ylabel: 'density' });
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
    ui.readout.textContent = `k = ${k}:  κ₃ = ${fmt(m3, 2)} (formula ${fmt(k3 / Math.sqrt(k), 2)}),  ` +
      `κ₄ = kurt(z_k) = ${fmt(m4, 2)} (formula ${fmt(k4 / k, 2)})  --  every extra summand moves z_k towards the Gaussian (κ₃ = κ₄ = 0)`;
  }
  draw();
}
