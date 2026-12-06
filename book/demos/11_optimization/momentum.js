// Heavy-ball momentum in the narrow valley (slide "Outlook: Momentum and Adam").
// f(x) = 1/2 x^T Q x, Q = diag(1, kappa), x^(0) = x^(-1) = (10, 1)^T;
// x^(k+1) = x^(k) - t grad f(x^(k)) + beta (x^(k) - x^(k-1)).
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, trace, column } = PR;
  const ui = layout(el, {
    title: 'Momentum damps the zig-zag',
    caption: 'Gray: gradient descent with the fixed step t_GD, blue: momentum with step t and weight β. The components across the ' +
      'valley change sign from step to step and cancel in the momentum term, the components along the valley add up. ' +
      '“Optimal values” sets t_GD = 2/(1+κ), t = 4/(√κ+1)², β = ((√κ−1)/(√κ+1))². Right: f after each step (log scale); ' +
      'the dashed line marks step 10.',
  });
  const plot = new Plot(ui.stage, { width: 470, height: 230, xlim: [-0.6, 10.8], ylim: [-1.6, 1.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const fT = trace(column(ui.stage), { width: 300, height: 230, xlabel: 'step k', ylabel: 'f(x⁽ᵏ⁾)', log: true });
  const kap = slider(ui.controls, 'κ', { min: 2, max: 100, step: 1, value: 10 }, draw);
  const tg = slider(ui.controls, 't_GD', { min: 0.01, max: 0.25, step: 0.0001, value: 0.1818, format: (v) => v.toFixed(3) }, draw);
  const tm = slider(ui.controls, 't (momentum)', { min: 0.01, max: 0.4, step: 0.0001, value: 0.2309, format: (v) => v.toFixed(3) }, draw);
  const be = slider(ui.controls, 'β', { min: 0, max: 0.99, step: 0.0001, value: 0.2699, format: (v) => v.toFixed(3) }, draw);
  const ns = slider(ui.controls, 'steps', { min: 1, max: 60, step: 1, value: 12 }, draw);
  function draw() {
    const k = kap.get(), n = Math.round(ns.get()), f = (x) => 0.5 * (x[0] ** 2 + k * x[1] ** 2), g = (x) => [x[0], k * x[1]];
    const gd = [[10, 1]], mo = [[10, 1]];
    let prev = [10, 1];
    for (let i = 0; i < n; i++) {
      const x = gd[i], d = g(x);
      gd.push([x[0] - tg.get() * d[0], x[1] - tg.get() * d[1]]);
      const y = mo[i], e = g(y), nx = [y[0] - tm.get() * e[0] + be.get() * (y[0] - prev[0]), y[1] - tm.get() * e[1] + be.get() * (y[1] - prev[1])];
      prev = y; mo.push(nx);
    }
    plot.clear().axes();
    for (const c of [1, 5, 20, 55]) plot.ellipse([0, 0], [[1, 0], [0, 1 / k]], Math.sqrt(2 * c), { color: C.lightgray, width: 1 });
    plot.point(0, 0, { color: C.green, r: 5 });
    const clip = (P) => P.filter((p) => Math.abs(p[0]) < 50 && Math.abs(p[1]) < 50);
    plot.line(clip(gd), { color: C.gray, width: 1.5 });
    clip(gd).forEach((p) => plot.point(p[0], p[1], { color: C.gray, r: 2.5 }));
    plot.line(clip(mo), { color: C.base, width: 2.5 });
    clip(mo).forEach((p) => plot.point(p[0], p[1], { color: C.base, r: 3 }));
    const at = (P, j) => fmt(f(P[Math.min(j, n)]), 3);
    const fl = (P) => P.map((p) => Math.min(Math.max(f(p), 1e-16), 1e12));
    fT.update([{ values: fl(gd), color: C.gray }, { values: fl(mo), color: C.base }], { mark: n >= 10 ? 10 : null, xlim: [0, Math.max(n, 10)] });
    fT.plot.tag(fT.plot.xlim[1], fT.plot.ylim[1], `GD ${at(gd, n)}`, { align: 'right', baseline: 'top', color: C.gray, size: 10 });
    fT.plot.tag(fT.plot.xlim[1], fT.plot.ylim[1] - 0.09 * (fT.plot.ylim[1] - fT.plot.ylim[0]), `momentum ${at(mo, n)}`, { align: 'right', baseline: 'top', color: C.base, size: 10 });
    ui.readout.textContent = `start f = ${fmt(f([10, 1]))}` + (n >= 10 ? `;  after 10 steps: ${at(gd, 10)} (GD) vs. ${at(mo, 10)} (momentum)` : '');
  }
  button(ui.controls, 'Optimal values for κ', () => {
    const k = kap.get(), s = Math.sqrt(k);
    tg.set(2 / (1 + k)); tm.set(4 / (s + 1) ** 2); be.set(((s - 1) / (s + 1)) ** 2); draw();
  });
  draw();
}
