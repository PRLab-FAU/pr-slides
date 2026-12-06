// Fisher information as curvature of the KL divergence (Geek Break "Fisher information (1/3)-(3/3)"):
// KL(θ ‖ θ + δ) ≈ ½ I δ² with I = E[s²]; coin with P(head) = θ (I = 1/(θ(1 − θ))) and Gaussian mean (I = 1/σ²).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, legend, fmt } = PR;
  const ui = layout(el, {
    title: 'KL divergence for a small parameter change δ',
    caption: 'Blue: the exact KL(θ ‖ θ + δ); orange dashed: the parabola ½ I δ² with the Fisher information I. ' +
      'The dashed vertical line marks the chosen δ.',
  });
  const P = new Plot(ui.stage, { width: 440, height: 300, xlim: [-0.5, 0.5], ylim: [0, 0.3], xlabel: 'δ', ylabel: 'KL' });
  legend(ui.stage, [[C.base, 'exact KL', '-'], [C.orange, '½ I δ²', '-']]);
  const model = select(ui.controls, 'model', [['coin', 'coin, P(head) = θ'], ['gauss', 'Gaussian N(μ, σ²), parameter μ']], 'coin', draw);
  model.set('coin');
  const th = slider(ui.controls, 'θ (coin)', { min: 0.05, max: 0.95, step: 0.01, value: 0.3 }, draw);
  const sg = slider(ui.controls, 'σ (Gaussian)', { min: 0.5, max: 2, step: 0.05, value: 1 }, draw);
  const dl = slider(ui.controls, 'δ', { min: -0.5, max: 0.5, step: 0.01, value: 0.1 }, draw);
  function draw() {
    const coin = model.get() === 'coin', t = th.get(), s = sg.get();
    const I = coin ? 1 / (t * (1 - t)) : 1 / (s * s);
    const range = coin ? [Math.max(-0.5, -t + 0.005), Math.min(0.5, 1 - t - 0.005)] : [-1.5, 1.5];
    const kl = coin ? (d) => t * Math.log(t / (t + d)) + (1 - t) * Math.log((1 - t) / (1 - t - d)) : (d) => d * d / (2 * s * s);
    const ymax = Math.min(Math.max(kl(range[0]), kl(range[1]), 0.5 * I * range[0] ** 2, 0.5 * I * range[1] ** 2), coin ? 1 : 10) * 1.45;
    P.setLimits(coin ? [-0.5, 0.5] : [-1.5, 1.5], [0, ymax]);
    P.clear().axes({ origin: true });
    P.fn(kl, { color: C.base, width: 3, domain: range });
    P.fn((d) => 0.5 * I * d * d, { color: C.orange, width: 2, dash: [6, 4] });
    const d = Math.min(Math.max(dl.get() * (coin ? 1 : 3), range[0]), range[1]);
    P.line([[d, 0], [d, ymax]], { color: C.gray, width: 1, dash: [3, 3] });
    const kd = kl(d), qd = 0.5 * I * d * d;
    P.point(d, kd, { color: C.base, r: 4 }); P.point(d, qd, { color: C.orange, r: 4 });
    const xr = P.xlim[1], dy = ymax * 0.085;
    P.tag(xr, ymax, `I = E[s²] = ${fmt(I)}`, { align: 'right', baseline: 'top', size: 11 });
    P.tag(xr, ymax - dy, `δ = ${fmt(d)}:  exact KL = ${fmt(kd)}`, { align: 'right', baseline: 'top', size: 11, color: C.base });
    P.tag(xr, ymax - 2 * dy, `½ I δ² = ${fmt(qd)}`, { align: 'right', baseline: 'top', size: 11, color: C.orange });
    ui.readout.textContent = coin ? `score s = 1/θ = ${fmt(1 / t)} (head), −1/(1−θ) = ${fmt(-1 / (1 - t))} (tail); E[s] = 0`
      : 'score s(x) = (x − μ)/σ², E[s] = 0; ½ I δ² is exact for the Gaussian mean';
  }
  draw();
}
