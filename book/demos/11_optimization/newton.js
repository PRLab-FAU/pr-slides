// Newton vs. gradient descent (slides "Newton's Method" ..., "Newton vs. Gradient Descent", "Damped Newton's Method").
// f(x) = e^(x1 + 3 x2 - 0.1) + e^(x1 - 3 x2 - 0.1) + e^(-x1 - 0.1) (Boyd & Vandenberghe), x* = (-0.3466, 0)^T.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, fmt, la, trace, bars, column } = PR;
  const ui = layout(el, {
    title: 'Newton step vs. negative gradient',
    caption: 'Gray: level sets, green: the minimum x*. Drag the black start x. Blue arrow: −∇f (shortened to length 0.6), ' +
      'orange arrow: the full Newton step −∇²f(x)⁻¹∇f(x), orange ellipse: the unit ball {u : uᵀ∇²f(x)u ≤ c} of the local Hessian ' +
      'norm. Paths: gradient descent (blue) and damped Newton (orange), both with backtracking line search. Right: the error ' +
      'f − f* per step (log scale) and the steps each method needs until f − f* < 10⁻¹⁰.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 380, xlim: [-1.6, 0.6], ylim: [-0.9, 0.95], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const errT = trace(col, { width: 300, height: 190, xlabel: 'step k', ylabel: 'f − f*', log: true });
  const steps = bars(col, { width: 300, height: 170, ylabel: 'steps to 10⁻¹⁰', format: (v) => v.toFixed(0) });
  const paths = checkbox(ui.controls, 'show the paths', true, draw);
  const alS = slider(ui.controls, 'α (backtracking)', { min: 0.05, max: 0.5, step: 0.05, value: 0.25 }, draw);
  const e = Math.exp;
  const f = (p) => e(p[0] + 3 * p[1] - 0.1) + e(p[0] - 3 * p[1] - 0.1) + e(-p[0] - 0.1);
  const grad = (p) => { const a = e(p[0] + 3 * p[1] - 0.1), b = e(p[0] - 3 * p[1] - 0.1), c = e(-p[0] - 0.1); return [a + b - c, 3 * a - 3 * b]; };
  const hess = (p) => { const a = e(p[0] + 3 * p[1] - 0.1), b = e(p[0] - 3 * p[1] - 0.1), c = e(-p[0] - 0.1); return [[a + b + c, 3 * a - 3 * b], [3 * a - 3 * b, 9 * a + 9 * b]]; };
  const xs = [-Math.log(2) / 2, 0], fs = f(xs);
  let x = [-1, 0.7];
  plot.draggable(() => x, (a, b) => { x = [a, b]; draw(); });
  function descend(newton) {
    let p = x;
    const path = [p];
    for (let k = 0; k < 500; k++) {
      const g = grad(p);
      if (f(p) - fs < 1e-10) break;
      const d = newton ? la.scale(la.solve(hess(p), g), -1) : la.scale(g, -1), sl = la.dot(g, d);
      let t = 1;
      while (f(la.add(p, la.scale(d, t))) > f(p) + alS.get() * t * sl && t > 1e-12) t *= 0.5;
      p = la.add(p, la.scale(d, t)); path.push(p);
    }
    return path;
  }
  function draw() {
    plot.clear().axes();
    for (const v of [0.05, 0.2, 0.5, 1, 2, 4, 8]) plot.contour((a, b) => f([a, b]), fs + v, { color: "#b5b5b5", width: 1, n: 100 });
    plot.point(xs[0], xs[1], { color: C.green, r: 5, label: 'x*' });
    const g = grad(x), H = hess(x), nt = la.scale(la.solve(H, g), -1), gn = Math.hypot(...g);
    plot.ellipse(x, la.inv(H), Math.sqrt(0.6), { color: PR.alpha(C.orange, 0.7), width: 1.5 });
    const gd = descend(false), nw = descend(true);
    if (paths.get()) {
      plot.line(gd, { color: C.base, width: 1.5 });
      plot.line(nw, { color: C.orange, width: 2 });
      nw.forEach((p) => plot.point(p[0], p[1], { color: C.orange, r: 3 }));
    }
    plot.arrow(x, la.add(x, la.scale(g, -0.6 / gn)), { color: C.blue, label: '−∇f' });
    plot.arrow(x, la.add(x, nt), { color: C.orange, label: 'Newton step' });
    plot.point(x[0], x[1], { color: C.black, r: 5, label: 'x' });
    const land = la.add(x, nt);
    if (land[0] > plot.xlim[0] && land[0] < plot.xlim[1] && land[1] > plot.ylim[0] && land[1] < plot.ylim[1]) {
      plot.point(land[0], land[1], { color: C.orange, shape: 'x', r: 5 });
      plot.tag(land[0] + 0.02, land[1] - 0.03, `(${fmt(land[0])}, ${fmt(land[1])})`, { align: 'left', baseline: 'top', color: C.orange, size: 10 });
    }
    // error per step and steps until f - f* < 1e-10
    const err = (P) => P.map((p) => Math.max(f(p) - fs, 1e-16));
    errT.update([{ values: err(gd), color: C.base }, { values: err(nw), color: C.orange }]);
    steps.update([{ label: 'gradient descent', value: gd.length - 1, color: C.base }, { label: 'damped Newton', value: nw.length - 1, color: C.orange }]);
    ui.readout.textContent = `∇f = (${fmt(g[0], 4)}, ${fmt(g[1], 4)}),  Newton step (${fmt(nt[0])}, ${fmt(nt[1])})`;
  }
  draw();
}
