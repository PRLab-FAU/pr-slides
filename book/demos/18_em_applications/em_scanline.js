// EM segmentation of the 1-D scanline with and without bias correction
// (slides: "The M-Step Is a Smoothing Filter", "EM-Algorithm", "EM-Algorithm (cont.)", "The Chicken-and-Egg Loop").
// E-step: W_iG = p(G) N(Y_i; mu_G + beta_i, psi) / sum;  M-step (Wells): beta_i = [F R]_i / [F psi^-1]_i, F Gaussian low-pass.
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, button, checkbox, rng, fmt, column, trace } = PR;
  const ui = layout(el, {
    title: 'Adaptive segmentation of a scanline: E-step labels, M-step smooths',
    caption: 'Top: the log intensities Y_i coloured by their current label argmax_Γ W_iΓ (blue CSF, orange GM, green WM); ' +
      'red crosses mark label errors; dashed lines: the class means shifted by the bias estimate, μ_Γ + β̂_i. ' +
      'Bottom: per-voxel residuals R̄_i / ψ̄⁻¹_i (light dots), the low-pass bias estimate β̂ (orange) and the true β (gray dashed). ' +
      'Right: the label errors and the mean bias error mean|β̂ − β| after every iteration. ' +
      'Uncheck “estimate the bias” for plain ML segmentation.',
  });
  const left = column(ui.stage), right = column(ui.stage);
  const top = new Plot(left, { width: 470, height: 230, xlim: [0, 100], ylim: [-0.5, 1.6], xlabel: 's', ylabel: 'Y' });
  const bot = new Plot(left, { width: 470, height: 180, xlim: [0, 100], ylim: [-0.5, 0.6], xlabel: 's', ylabel: 'β' });
  const n = 101, MU = [0, Math.log(1.8), Math.log(3)], PSI = 0.05 ** 2;
  const tissue = (s) => (s < 12 || s >= 88 ? 0 : s < 32 || s >= 68 ? 1 : 2);
  const tErr = trace(right, { width: 300, height: 200, xlabel: 'iteration', ylabel: 'label errors' });
  const tBias = trace(right, { width: 300, height: 200, xlabel: 'iteration', ylabel: 'mean |β̂ − β|' });
  const sa = slider(ui.controls, 'bias amplitude A', { min: 0, max: 0.6, step: 0.01, value: 0.3 }, reset);
  const sn = slider(ui.controls, 'noise std', { min: 0, max: 0.15, step: 0.005, value: 0.05 }, reset);
  const sf = slider(ui.controls, 'filter width σ_F', { min: 1, max: 40, step: 1, value: 12, format: (v) => v.toFixed(0) }, () => { draw(); });
  const est = checkbox(ui.controls, 'estimate the bias', true, reset);
  let seed = 1, Y, truth, beta, W, it, errs, maes;
  function eStep() {
    W = Y.map((y, i) => {
      const a = MU.map((m) => -((y - m - beta[i]) ** 2) / (2 * PSI)), M = Math.max(...a);
      const e = a.map((v) => Math.exp(v - M)), s = e[0] + e[1] + e[2];      // uniform p(Gamma) cancels
      return e.map((v) => v / s);
    });
    maes.push(beta.reduce((a, b, i) => a + Math.abs(b - truth[i]), 0) / n);
    errs.push(W.reduce((c, w, i) => c + (w.indexOf(Math.max(...w)) !== tissue(i) ? 1 : 0), 0));
  }
  function residuals() {     // R_i / psi^-1_i, and the M-step estimate with Gaussian low-pass F
    const R = W.map((w, i) => w.reduce((s, wk, k) => s + wk * (Y[i] - MU[k]) / PSI, 0)), P = W.map((w) => w.reduce((s, wk) => s + wk / PSI, 0));
    const sig = sf.get(), F = (d) => Math.exp(-d * d / (2 * sig * sig));
    const b = R.map((_, i) => { let num = 0, den = 0; for (let j = Math.max(0, i - 3 * sig); j <= Math.min(n - 1, i + 3 * sig); j++) { const f = F(i - j); num += f * R[j]; den += f * P[j]; } return num / den; });
    return { r: R.map((v, i) => v / P[i]), b };
  }
  function mStep() { if (est.get()) beta = residuals().b; }
  function reset() {
    const r = rng(seed), A = sa.get();
    truth = Array.from({ length: n }, (_, s) => A * Math.sin(Math.PI * (s - 30) / 100));
    Y = truth.map((b, s) => MU[tissue(s)] + b + sn.get() * r.normal());
    beta = new Array(n).fill(0); it = 0; errs = []; maes = [];
    eStep(); draw();
  }
  function step() {
    mStep(); eStep(); it++; draw();
    return it < 30 && !(errs.length > 3 && errs[errs.length - 1] === errs[errs.length - 2] && errs[errs.length - 2] === errs[errs.length - 3]);
  }
  function draw() {
    top.clear(); top.axes();
    for (let k = 0; k < 3; k++) top.line(beta.map((b, i) => [i, MU[k] + b]), { color: CLASS[k], width: 1.2, dash: [5, 4] });
    Y.forEach((y, i) => {
      const lab = W[i].indexOf(Math.max(...W[i]));
      top.point(i, y, { color: CLASS[lab], r: 3 });
      if (lab !== tissue(i)) top.point(i, -0.4, { color: C.red, shape: 'x', r: 4 });
    });
    bot.clear(); bot.axes();
    const { r } = residuals();
    r.forEach((v, i) => bot.point(i, Math.max(-0.5, Math.min(0.6, v)), { color: C.light, r: 2 }));
    bot.line(truth.map((b, i) => [i, b]), { color: C.gray, width: 1.5, dash: [6, 4] });
    bot.line(beta.map((b, i) => [i, b]), { color: C.orange, width: 2.5 });
    const xl = [0, Math.max(8, it)], e = errs[errs.length - 1], m = maes[maes.length - 1];
    tErr.update([{ values: errs, color: C.red }], { mark: it, xlim: xl, ylim: [0, Math.max(5, ...errs) * 1.3] });
    tErr.plot.tag(xl[1], tErr.plot.ylim[1], `${e} of ${n} wrong`, { align: 'right', baseline: 'top', size: 10, color: C.red });
    tBias.update([{ values: maes, color: C.orange }], { mark: it, xlim: xl, ylim: [0, Math.max(0.05, ...maes) * 1.3] });
    tBias.plot.tag(xl[1], tBias.plot.ylim[1], `mean |β̂ − β| = ${fmt(m, 3)}`, { align: 'right', baseline: 'top', size: 10, color: C.orange });
    ui.readout.textContent = `iteration ${it}: ${e} label errors of ${n}` + (est.get() ? '' : '  (bias not estimated: plain ML)');
  }
  const anim = PR.animator(step, 500);
  button(ui.controls, 'EM iteration', () => { anim.stop(); step(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset', () => { anim.stop(); reset(); });
  button(ui.controls, 'New noise', () => { anim.stop(); seed++; reset(); });
  reset();
}
