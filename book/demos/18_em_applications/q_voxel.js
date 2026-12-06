// Wells' Q-function for one voxel: the E-step replaces the log of a sum by a parabola that touches it
// (slides: Geek Breaks "Wells' Q-function (1/2) One voxel, two tissues" and "(2/2) The whole image").
// Y_i = 1.35, mu = 1.0, 1.5, psi = 0.1^2, p = 1/2, no bias prior; start beta = 0.15 -> 0.312 -> 0.350.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, linspace, column, trace } = PR;
  const ui = layout(el, {
    title: 'Wells’ Q-function: one voxel, two tissues',
    caption: 'Blue: log p(Y_i | β_i), the log of a two-component mixture -- one peak per tissue explanation. Orange: the bound ' +
      'Σ_Γ W_iΓ log(p(Γ) N(Y_i; μ_Γ + β_i, ψ) / W_iΓ) built in the E-step at the current β_i (dot); it touches the blue curve there. ' +
      'The M-step jumps to its top, Σ_Γ W_iΓ (Y_i − μ_Γ) (ring). Right: log p and β_i after every EM step -- log p never ' +
      'decreases. Change the start to land in the other peak.',
  });
  const plot = new Plot(ui.stage, { width: 470, height: 320, xlim: [-0.3, 0.6], ylim: [-3, 1.2], xlabel: 'bias β_i', ylabel: 'log p' });
  const col = column(ui.stage);
  const tLp = trace(col, { width: 300, height: 155, xlabel: 'EM step j', ylabel: 'log p(Y_i | β⁽ʲ⁾)' });
  const tB = trace(col, { width: 300, height: 155, xlabel: 'EM step j', ylabel: 'β⁽ʲ⁾' });
  const MU = [1.0, 1.5], PSI = 0.01;
  const sy = slider(ui.controls, 'observation Y_i', { min: 1.0, max: 1.6, step: 0.01, value: 1.35 }, reset);
  const s0 = slider(ui.controls, 'start β⁽⁰⁾', { min: -0.3, max: 0.6, step: 0.01, value: 0.15 }, reset);
  const lN = (y, m) => -((y - m) ** 2) / (2 * PSI) - 0.5 * Math.log(2 * Math.PI * PSI);
  const logp = (y, b) => { const a = MU.map((m) => Math.log(0.5) + lN(y, m + b)), M = Math.max(...a); return M + Math.log(Math.exp(a[0] - M) + Math.exp(a[1] - M)); };
  const Wof = (y, b) => { const a = MU.map((m) => lN(y, m + b)), M = Math.max(...a), e = a.map((v) => Math.exp(v - M)); return e.map((v) => v / (e[0] + e[1])); };
  const bound = (y, W, b) => W.reduce((s, w, k) => s + (w > 1e-300 ? w * (Math.log(0.5) + lN(y, MU[k] + b) - Math.log(w)) : 0), 0);
  let hist = [];
  function reset() { hist = [s0.get()]; draw(); }
  function step() {
    const y = sy.get(), b = hist[hist.length - 1], W = Wof(y, b);
    const bn = W[0] * (y - MU[0]) + W[1] * (y - MU[1]);
    hist.push(bn); draw();
    return Math.abs(bn - b) > 1e-6 && hist.length < 30;
  }
  const anim = PR.animator(step, 700);
  button(ui.controls, 'EM step', () => { anim.stop(); step(); });
  button(ui.controls, 'Run', () => anim.start());
  button(ui.controls, 'Reset', () => { anim.stop(); reset(); });
  function draw() {
    const y = sy.get(), grid = linspace(-0.3, 0.6, 300);
    plot.clear(); plot.axes();
    plot.line(grid.map((b) => [b, logp(y, b)]).filter((p) => p[1] > -4), { color: C.base, width: 2.5 });
    const b = hist[hist.length - 1], W = Wof(y, b);
    plot.line(grid.map((u) => [u, bound(y, W, u)]).filter((p) => p[1] > -4), { color: C.orange, width: 2, dash: [6, 4] });
    hist.forEach((h, j) => plot.point(h, logp(y, h), { color: j === hist.length - 1 ? C.orange : C.gray, r: j === hist.length - 1 ? 6 : 4 }));
    const top = W[0] * (y - MU[0]) + W[1] * (y - MU[1]);
    plot.point(top, bound(y, W, top), { color: C.orange, shape: 'ring', r: 5 });
    plot.tag(0.59, 1.15, `W_i = (${W.map((v) => v.toFixed(3)).join(', ')}),  top of the bound at β = ${top.toFixed(3)}`, { align: 'right', baseline: 'top', size: 10, color: C.orange });
    // log p and beta per EM step, with the current values
    const j = hist.length - 1, lp = hist.map((v) => logp(y, v)), xl = [0, Math.max(5, j)];
    const lpMin = Math.min(...lp), lpMax = Math.max(...lp), pad = Math.max(0.3, 0.35 * (lpMax - lpMin));
    tLp.update([{ values: lp, color: C.base }], { mark: j, xlim: xl, ylim: [lpMin - 0.15 * pad, lpMax + pad] });
    tLp.plot.tag(xl[1], tLp.plot.ylim[1], `log p = ${lp[j].toFixed(3)}`, { align: 'right', baseline: 'top', size: 10, color: C.base });
    const bMin = Math.min(...hist), bMax = Math.max(...hist), bp = Math.max(0.05, 0.35 * (bMax - bMin));
    tB.update([{ values: hist, color: C.orange }], { mark: j, xlim: xl, ylim: [bMin - 0.15 * bp, bMax + bp] });
    tB.plot.tag(xl[1], tB.plot.ylim[1], `step ${j}: β = ${hist[j].toFixed(3)}`, { align: 'right', baseline: 'top', size: 10, color: C.orange });
    ui.readout.textContent = '';
  }
  reset();
}
