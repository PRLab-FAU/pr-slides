// The classifier cascade (slides "Face Detection (cont.)" -- cascade, final classifier table, Geek Break "Cascade (1/2)
// Rates multiply", "Cascade (2/2) Expected cost per window"): overall rates D = Π d_l, F = Π f_l; expected number of
// features per (non-face) window Σ_l n_l Π_{j<l} f_j with the 32 stages 2, 5, 20×3, 50×2, 100×5, 200×20 of the table.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Why the cascade is accurate and fast',
    caption: 'Left: overall detection rate D (green) and false-positive rate F (red) after L stages, each with rates d and f ' +
      '(log scale). Right: expected number of features evaluated per stage for a non-face window, with f₁ = 0.4, f₂ = 0.2 ' +
      'from the table and the slider value for all later stages; the total is written in the plot.',
  });
  const L = new Plot(ui.stage, { width: 330, height: 280, xlim: [0.5, 32.5], ylim: [-8, 0.3], xlabel: 'stages L', ylabel: 'log₁₀ rate' });
  const R = new Plot(ui.stage, { width: 360, height: 280, xlim: [0.3, 32.7], ylim: [0, 2.4], xlabel: 'stage l', ylabel: 'E{features}' });
  const ds = slider(ui.controls, 'detection rate d per stage', { min: 0.9, max: 0.999, step: 0.001, value: 0.99 }, draw);
  const fs = slider(ui.controls, 'false-positive rate f per stage', { min: 0.1, max: 0.9, step: 0.05, value: 0.3 }, draw);
  const Ls = slider(ui.controls, 'stages L', { min: 1, max: 32, step: 1, value: 10, format: (v) => v.toFixed(0) }, draw);
  const fl = slider(ui.controls, 'f of stages 3-32 (right)', { min: 0.1, max: 0.9, step: 0.05, value: 0.5 }, draw);
  const n = [2, 5, 20, 20, 20, 50, 50, ...Array(5).fill(100), ...Array(20).fill(200)];   // 4667 features in total
  function draw() {
    const d = ds.get(), f = fs.get(), Lc = Math.round(Ls.get()), fLate = fl.get();
    L.clear().axes({ yticks: [-8, -6, -4, -2, 0], xticks: [1, 8, 16, 24, 32] });
    const D = [], F = [];
    for (let l = 1; l <= 32; l++) { D.push([l, Math.max(-8, l * Math.log10(d))]); F.push([l, Math.max(-8, l * Math.log10(f))]); }
    L.line(D, { color: C.green, width: 2.5 }); L.line(F, { color: C.red, width: 2.5 });
    L.line([[Lc, -8], [Lc, 0.3]], { color: C.gray, width: 1, dash: [4, 4] });
    const lD = Math.max(-8, Lc * Math.log10(d)), lF = Math.max(-8, Lc * Math.log10(f)), rt = Lc > 20;
    L.point(Lc, lD, { color: C.green, r: 4 }).point(Lc, lF, { color: C.red, r: 4 });
    L.tag(Lc + (rt ? -0.6 : 0.6), lD, `D = ${fmt(d ** Lc, 3)}`, { align: rt ? 'right' : 'left', baseline: 'top', size: 10, color: C.darkgreen });
    L.tag(Lc + (rt ? -0.6 : 0.6), lF, `F = ${f ** Lc < 1e-3 ? (f ** Lc).toExponential(1) : fmt(f ** Lc, 2)}`, { align: rt ? 'right' : 'left', baseline: rt ? 'bottom' : 'top', size: 10, color: C.red });
    const fr = (l) => (l === 1 ? 0.4 : l === 2 ? 0.2 : fLate);
    let reach = 1, total = 0; const cost = [];
    for (let l = 1; l <= 32; l++) { cost.push(n[l - 1] * reach); total += n[l - 1] * reach; reach *= fr(l); }
    R.clear().axes({ xticks: [1, 8, 16, 24, 32] });
    cost.forEach((c, l) => R.line([[l + 0.6, 0], [l + 0.6, Math.min(2.4, c)], [l + 1.4, Math.min(2.4, c)], [l + 1.4, 0]], { color: C.base, width: 1, fill: alpha(C.base, .5) }));
    R.tag(32.5, 2.35, `expected ${fmt(total, 3)} features per window`, { align: 'right', baseline: 'top', size: 11 });
    R.tag(32.5, 2.12, `instead of ${n.reduce((a, b) => a + b, 0)};  stages 9-32: ${fmt(cost.slice(8).reduce((a, b) => a + b, 0), 2)}`, { align: 'right', baseline: 'top', size: 10, color: C.gray });
    ui.readout.textContent = '';
  }
  draw();
}
