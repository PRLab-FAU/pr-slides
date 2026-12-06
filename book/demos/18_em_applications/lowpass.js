// Why the M-step operator H is a low-pass filter
// (slides: "Gradient Computation (cont.)", Geek Breaks "Why is H a low-pass filter? (1/3) One voxel, (2/3) Many voxels, (3/3) Waves").
// beta_hat = P (P + N)^-1 r with prior P_ij = s exp(-(i-j)^2/(2 l^2)), noise N = psi_bar I; per wave G = S / (S + psi_bar).
export function mount(el, PR) {
  const { C, Plot, layout, slider, la, fmt } = PR;
  const ui = layout(el, {
    title: 'The bias estimate is a smoothing filter',
    caption: 'Left: row 50 of the filter P(P + N)⁻¹ (n = 100): the weights with which the residuals r_j around voxel 50 enter ' +
      'β̂₅₀ -- a smooth bump. Right: the gain G(ω) = S(ω)/(S(ω) + ψ̄) per wave of frequency ω; long waves pass, short waves ' +
      '(noise) are removed. Slide values: l = 15, √s = 0.3, √ψ̄ = 0.05.',
  });
  const left = new Plot(ui.stage, { width: 340, height: 280, xlim: [20, 80], ylim: [-0.03, 0.1], xlabel: 'voxel j', ylabel: 'weight' });
  const right = new Plot(ui.stage, { width: 340, height: 280, xlim: [0, 0.5], ylim: [0, 1.1], xlabel: 'ω [rad/voxel]', ylabel: 'G(ω)' });
  const sl = slider(ui.controls, 'correlation length l', { min: 2, max: 30, step: 1, value: 15, format: (v) => v.toFixed(0) }, draw);
  const ss = slider(ui.controls, 'prior std √s', { min: 0.05, max: 1, step: 0.01, value: 0.3 }, draw);
  const sn = slider(ui.controls, 'noise std √ψ̄', { min: 0.01, max: 0.3, step: 0.01, value: 0.05 }, draw);
  const n = 100;
  function draw() {
    const l = sl.get(), s = ss.get() ** 2, psi = sn.get() ** 2;
    const P = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => s * Math.exp(-((i - j) ** 2) / (2 * l * l))));
    const PN = P.map((row, i) => row.map((v, j) => v + (i === j ? psi : 0)));
    const w = la.solve(PN, P.map((row) => row[50]));      // row 50 of P (P+N)^-1 = (P+N)^-1 P e_50 (symmetry)
    const peak = Math.max(...w), sum = w.reduce((a, b) => a + b, 0);
    let lo = 50, hi = 50; while (lo > 0 && w[lo - 1] >= peak / 2) lo--; while (hi < n - 1 && w[hi + 1] >= peak / 2) hi++;
    left.setLimits([20, 80], [Math.min(-0.03, Math.min(...w) * 1.2), Math.max(0.1, peak * 1.15)]);
    left.clear(); left.axes();
    left.line(w.map((v, j) => [j, v]), { color: C.blue, width: 2.5 });
    w.forEach((v, j) => { if (j >= 20 && j <= 80) left.point(j, v, { color: C.blue, r: 2 }); });
    right.clear(); right.axes();
    const S = (om) => s * Math.sqrt(2 * Math.PI) * l * Math.exp(-l * l * om * om / 2);
    right.fn((om) => S(om) / (S(om) + psi), { color: C.blue, width: 2.5 });
    const ratio = s * Math.sqrt(2 * Math.PI) * l / psi, wh = ratio > 1 ? Math.sqrt(2 * Math.log(ratio)) / l : 0;
    if (wh > 0 && wh < 0.5) { right.line([[wh, 0], [wh, 0.5]], { color: C.orange, width: 1.5, dash: [4, 3] }); right.point(wh, 0.5, { color: C.orange }); }
    ui.readout.textContent = `one voxel: gain s/(s + ψ̄) = ${fmt(s / (s + psi), 3)};  row 50: peak ${fmt(peak, 3)}, half maximum between voxels ${lo} and ${hi}, ` +
      `weights sum to ${fmt(sum, 3)};  G = ½ at ω = ${fmt(wh, 3)} (period ${wh > 0 ? fmt(2 * Math.PI / wh, 3) : '∞'} voxels)`;
  }
  draw();
}
