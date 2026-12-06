// Gradient descent in a narrow valley (slides "Gradient Descent Methods", "Gradient Descent in a Narrow Valley",
// Geek Breaks "Narrow valleys (1/3)-(3/3)"). f(x) = 1/2 x^T Q x, Q = diag(1, kappa), x^(0) = (10, 1)^T.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, la, trace, bars, column } = PR;
  const ui = layout(el, {
    title: 'Zig-zag in a narrow valley',
    caption: 'Level sets of f(x) = ½xᵀQx with Q = diag(1, κ); the minimum x* = 0 is green. Drag the start x⁽⁰⁾. Blue: the ' +
      'iterates of the chosen method (up to 60 steps). Exact line search uses t = gᵀg / (gᵀQg) with the gradient g = Qx. ' +
      'Right: the error f⁽ᵏ⁾/f⁽⁰⁾ per step (dashed: the worst case r²ᵏ), and the steps each method needs to reach 10⁻⁶·f⁽⁰⁾.',
  });
  const plot = new Plot(ui.stage, { width: 470, height: 250, xlim: [-1, 11], ylim: [-2.6, 2.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const err = trace(col, { width: 300, height: 150, xlabel: 'step k', ylabel: 'f⁽ᵏ⁾/f⁽⁰⁾', log: true });
  const cmp = bars(col, { width: 300, height: 140, ylabel: 'steps to 10⁻⁶' });
  const meth = select(ui.controls, 'method', [['exact', 'gradient descent, exact line search'], ['fixed', 'gradient descent, fixed t'], ['newton', 'Newton']], 'exact', draw); meth.set('exact');
  const kap = slider(ui.controls, 'κ', { min: 1, max: 100, step: 1, value: 10 }, draw);
  const tf = slider(ui.controls, 'fixed t = c·2/(1+κ), c', { min: 0.1, max: 1.1, step: 0.05, value: 1 }, draw);
  let x0 = [10, 1];
  plot.draggable(() => x0, (a, b) => { x0 = [a, b]; draw(); });
  // run a method from x0 for the current κ; returns the path (≤ 60 points), the relative errors and the steps to 1e-6
  function run(method) {
    const k = kap.get(), Q = [[1, 0], [0, k]], f = (x) => 0.5 * (x[0] ** 2 + k * x[1] ** 2);
    const path = [x0], rel = [1], f0 = Math.max(f(x0), 1e-300);
    let x = x0, steps = null;
    for (let i = 0; i < 400; i++) {
      const g = la.matvec(Q, x);
      if (method === 'newton') x = la.sub(x, [g[0] / 1, g[1] / k]);
      else {
        const t = method === 'exact' ? la.dot(g, g) / Math.max(la.dot(g, la.matvec(Q, g)), 1e-300) : tf.get() * 2 / (1 + k);
        x = la.sub(x, la.scale(g, t));
      }
      if (i < 60) { path.push(x); rel.push(f(x) / f0); }
      if (steps === null && f(x) <= 1e-6 * f0) { steps = i + 1; break; }
      if (!isFinite(f(x)) || f(x) > 1e12 * f0) break;
    }
    return { path, rel, steps };
  }
  function draw() {
    const k = kap.get();
    tf.el.style.display = meth.get() === 'fixed' ? '' : 'none';
    const { path, rel } = run(meth.get());
    plot.clear().axes();
    for (const c of [0.5, 2, 4.5, 12, 25, 50, 80]) plot.ellipse([0, 0], [[1, 0], [0, 1 / k]], Math.sqrt(2 * c), { color: C.lightgray, width: 1 });
    plot.point(0, 0, { color: C.green, r: 5 });
    const vis = path.filter((p) => Math.abs(p[0]) < 1e3 && Math.abs(p[1]) < 1e3);
    plot.line(vis, { color: C.base, width: 1.8 });
    vis.forEach((p, i) => plot.point(p[0], p[1], { color: i ? C.base : C.black, r: i ? 2.5 : 5, label: i ? null : 'x⁽⁰⁾' }));
    // error per step and the worst-case rate r^(2k) of gradient descent with exact line search
    const r2 = ((k - 1) / (k + 1)) ** 2, n = Math.max(rel.length - 1, 1);
    const worst = Array.from({ length: n + 1 }, (_, i) => Math.max(r2 ** i, 1e-16));
    err.update([{ values: worst, color: C.gray, dash: [4, 3] }, { values: rel.map((v) => Math.max(v, 1e-16)), color: C.base }]);
    err.plot.tag(err.plot.xlim[1], err.plot.ylim[1], `r² = ${fmt(r2, 2)} per step`, { align: 'right', baseline: 'top', color: C.gray, size: 10 });
    // steps of the three methods to 1e-6 (capped at 400)
    const ms = [['exact', 'exact t'], ['fixed', 'fixed t'], ['newton', 'Newton']];
    cmp.update(ms.map(([m, label]) => { const s = run(m).steps; return { label, value: s ?? 400, color: m === meth.get() ? C.base : C.lightgray, sub: s === null ? '> 400' : '' }; }));
    ui.readout.textContent = '';
  }
  draw();
}
