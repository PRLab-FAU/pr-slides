// How a bias flips the ML tissue decision of one voxel
// (slide: "Bias Breaks ML Segmentation"; model p(Y_i | Gamma, beta_i) = N(Y_i; mu_Gamma + beta_i, psi_Gamma), "Bayesian Approach (cont.)").
// Two tissues mu = 1.0, 1.5, psi = 0.1^2, equal priors; voxel of tissue 1 with beta_i = 0.35 observed at Y_i = 1.35.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, fmt, gaussPdf, alpha, column, bars } = PR;
  const ui = layout(el, {
    title: 'One voxel: ignoring the bias vs. modelling it',
    caption: 'Solid: class densities N(Y; μ_Γ, ψ) of tissue 1 (blue) and tissue 2 (orange) without bias. Dashed: the same ' +
      'densities shifted by the bias, N(Y; μ_Γ + β_i, ψ). Black line: the observed value Y_i of a tissue-1 voxel, ' +
      'Y_i = 1.0 + β_i + noise. Right: the posterior W_i1 of tissue 1 with and without the bias in the model (blue bar: ' +
      'decision tissue 1, correct; orange: tissue 2, wrong; dashed: the decision threshold ½), with the log ratio below.',
  });
  const plot = new Plot(ui.stage, { width: 470, height: 300, xlim: [0.5, 2.2], ylim: [0, 4.6], xlabel: 'Y', ylabel: 'density' });
  const col = column(ui.stage);
  const post = bars(col, { width: 300, height: 220, ylabel: 'posterior W_i1', ymax: 1.25 });
  const sb = slider(ui.controls, 'bias β_i', { min: -0.4, max: 0.6, step: 0.01, value: 0.35 }, draw);
  const se = slider(ui.controls, 'noise of this voxel', { min: -0.2, max: 0.2, step: 0.01, value: 0 }, draw);
  const ss = slider(ui.controls, 'class std √ψ', { min: 0.05, max: 0.3, step: 0.01, value: 0.1 }, draw);
  const mod = checkbox(ui.controls, 'model the bias (shift the densities)', true, draw);
  const MU = [1.0, 1.5];
  // W_i1 = 1 / (1 + exp(-log ratio)), log ratio = log N(Y; mu1 + b, psi) - log N(Y; mu2 + b, psi)
  const W1 = (y, b, s) => { const lr = ((y - MU[1] - b) ** 2 - (y - MU[0] - b) ** 2) / (2 * s * s); return { lr, w: 1 / (1 + Math.exp(-lr)) }; };
  function draw() {
    const b = sb.get(), s = ss.get(), y = MU[0] + b + se.get();
    plot.setLimits([0.5, 2.2], [0, 1.15 / (Math.sqrt(2 * Math.PI) * s)]);
    plot.clear(); plot.axes();
    const plain = W1(y, 0, s), adapt = W1(y, b, s), use = mod.get() ? adapt : plain;
    // decision regions along the Y axis (for the model in use)
    const bb = mod.get() ? b : 0;
    plot.field((x) => (W1(x, bb, s).w > 0.5 ? alpha(C.base, 0.08) : alpha(C.orange, 0.08)), 4);
    MU.forEach((m, k) => {
      const col = k ? C.orange : C.base;
      plot.fn((x) => gaussPdf(x, m, s), { color: col, width: 2.5 }, 400);
      if (mod.get()) plot.fn((x) => gaussPdf(x, m + b, s), { color: col, width: 2, dash: [6, 4] }, 400);
    });
    plot.line([[y, 0], [y, plot.ylim[1]]], { color: C.black, width: 2 });
    plot.text(y, plot.ylim[1] * 0.95, ` Y_i = ${fmt(y)}`, { align: 'left' });
    const bar = (label, r, on) => ({ label, value: r.w, color: r.w > 0.5 ? C.base : C.orange, sub: `log ratio ${fmt(r.lr, 3)}`, highlight: on });
    post.update([bar('ignoring bias', plain, use === plain), bar('modelling bias', adapt, use === adapt)]);
    post.plot.line([[0, 0.5], [2, 0.5]], { color: C.black, width: 1, dash: [4, 3] });
    post.plot.tag(2, 0.5, '½', { align: 'right', baseline: 'bottom', size: 10, color: C.gray });
    const dec = (r) => (r.w > 0.5 ? 'tissue 1 (correct)' : 'tissue 2 (wrong)');
    ui.readout.textContent = `ignoring the bias → ${dec(plain)};  modelling it → ${dec(adapt)}`;
  }
  draw();
}
