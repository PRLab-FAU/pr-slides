// Gradient descent in a narrow valley (slides "Gradient Descent Methods", "Gradient Descent in a Narrow Valley",
// Geek Breaks "Narrow valleys (1/3)-(3/3)"). f(x) = 1/2 x^T Q x, Q = diag(1, kappa), x^(0) = (10, 1)^T.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, la } = PR;
  const ui = layout(el, {
    title: 'Zig-zag in a narrow valley',
    caption: 'Level sets of f(x) = ½xᵀQx with Q = diag(1, κ); the minimum x* = 0 is green. Drag the start x⁽⁰⁾. Blue: the ' +
      'iterates of the chosen method (up to 60 steps). Exact line search uses t = gᵀg / (gᵀQg) with the gradient g = Qx.',
  });
  const plot = new Plot(ui.stage, { width: 470, height: 250, xlim: [-1, 11], ylim: [-2.6, 2.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const meth = select(ui.controls, 'method', [['exact', 'gradient descent, exact line search'], ['fixed', 'gradient descent, fixed t'], ['newton', 'Newton']], 'exact', draw); meth.set('exact');
  const kap = slider(ui.controls, 'κ', { min: 1, max: 100, step: 1, value: 10 }, draw);
  const tf = slider(ui.controls, 'fixed t = c·2/(1+κ), c', { min: 0.1, max: 1.1, step: 0.05, value: 1 }, draw);
  let x0 = [10, 1];
  plot.draggable(() => x0, (a, b) => { x0 = [a, b]; draw(); });
  function draw() {
    const k = kap.get(), Q = [[1, 0], [0, k]], f = (x) => 0.5 * (x[0] ** 2 + k * x[1] ** 2);
    tf.el.style.display = meth.get() === 'fixed' ? '' : 'none';
    const path = [x0];
    let x = x0, steps = null;
    const f0 = f(x0);
    for (let i = 0; i < 400; i++) {
      const g = la.matvec(Q, x);
      let nx;
      if (meth.get() === 'newton') nx = la.sub(x, [g[0] / 1, g[1] / k]);
      else {
        const t = meth.get() === 'exact' ? la.dot(g, g) / Math.max(la.dot(g, la.matvec(Q, g)), 1e-300) : tf.get() * 2 / (1 + k);
        nx = la.sub(x, la.scale(g, t));
      }
      x = nx;
      if (i < 60) path.push(x);
      if (steps === null && f(x) <= 1e-6 * f0) { steps = i + 1; break; }
      if (!isFinite(f(x)) || f(x) > 1e12) break;
    }
    plot.clear().axes();
    for (const c of [0.5, 2, 4.5, 12, 25, 50, 80]) plot.ellipse([0, 0], [[1, 0], [0, 1 / k]], Math.sqrt(2 * c), { color: C.lightgray, width: 1 });
    plot.point(0, 0, { color: C.green, r: 5 });
    const vis = path.filter((p) => Math.abs(p[0]) < 1e3 && Math.abs(p[1]) < 1e3);
    plot.line(vis, { color: C.base, width: 1.8 });
    vis.forEach((p, i) => plot.point(p[0], p[1], { color: i ? C.base : C.black, r: i ? 2.5 : 5, label: i ? null : 'x⁽⁰⁾' }));
    const r2 = ((k - 1) / (k + 1)) ** 2, f1 = path.length > 1 ? f(path[1]) / f0 : 0;
    ui.readout.textContent = `κ = ${k}:  worst-case factor r² = ((κ−1)/(κ+1))² = ${fmt(r2, 3)} per step (${r2 < 1e-12 ? 'one step suffices' : `≈ ${fmt(Math.log(10) / -Math.log(r2), 3)} steps per digit`});  ` +
      `this run: first step f⁽¹⁾/f⁽⁰⁾ = ${fmt(f1, 3)},  f below 10⁻⁶·f⁽⁰⁾ after ${steps === null ? 'more than 400 (or never)' : steps} steps`;
  }
  draw();
}
