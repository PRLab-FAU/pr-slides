// Least squares as a projection (slides "Norm Dependent Linear Regression", "The Range of a Matrix",
// "Least Squares as a Projection", "(cont.)"), drawn for m = 2 equations and d = 1 unknown: range(A) is a line in R².
// x̂ = (aᵀa)⁻¹aᵀb, Ax̂ = Pb, residual ⊥ range. Other norms: the closest point in their own unit-ball geometry.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, fmt, alpha, column, trace, linspace } = PR;
  const ui = layout(el, {
    title: 'Least squares drops b perpendicularly onto the range of A',
    caption: 'A = a is a single column, so range(A) = {x a} is the gray line. Drag a and b. Blue: the least-squares point Ax̂ = Pb with ' +
      'its residual (orange dashed), perpendicular to the line. Gray: the point x·a of the slider and its longer residual. ' +
      'Optional: the smallest L₁ diamond (green) and L_∞ square (purple) around b that touch the line, i.e. the closest points in these norms. ' +
      'Right: the residual length ‖xa − b‖ over x (blue: L₂, its minimum at x̂; green/purple: L₁, L_∞ if switched on); dashed: the slider x.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 370, xlim: [-1, 4.5], ylim: [-1, 3.5], equal: true, xlabel: 'component 1', ylabel: 'component 2' });
  const col = column(ui.stage);
  const tr = trace(col, { width: 320, height: 250, xlabel: 'x', ylabel: 'residual ‖xa − b‖' });
  const xgrid = linspace(-1, 2, 121);
  let a = [2, 0.7], b = [1.4, 2.4];
  plot.draggable(() => a, (u, v) => { a = [u, v]; draw(); });
  plot.draggable(() => b, (u, v) => { b = [u, v]; draw(); });
  const xs = slider(ui.controls, 'x', { min: -1, max: 2, step: 0.01, value: 1.4 }, draw);
  const other = checkbox(ui.controls, 'closest points for L₁ and L_∞', false, draw);
  // minimize the convex function g(t) on [lo, hi] by golden-section search
  function argmin(g, lo = -20, hi = 20) {
    const k = (Math.sqrt(5) - 1) / 2; let c = hi - k * (hi - lo), d = lo + k * (hi - lo);
    for (let i = 0; i < 80; i++) { if (g(c) < g(d)) hi = d; else lo = c; c = hi - k * (hi - lo); d = lo + k * (hi - lo); }
    return (lo + hi) / 2;
  }
  function draw() {
    const aa = a[0] * a[0] + a[1] * a[1];
    plot.clear(); plot.axes();
    if (aa < 1e-9) { tr.update([]); ui.readout.textContent = 'a = 0: the range is only the origin.'; return; }
    plot.line([[-6 * a[0], -6 * a[1]], [6 * a[0], 6 * a[1]]], { color: C.gray, width: 2 });
    const xh = (a[0] * b[0] + a[1] * b[1]) / aa, p = [xh * a[0], xh * a[1]], r = [p[0] - b[0], p[1] - b[1]];
    const x = xs.get(), q = [x * a[0], x * a[1]];
    plot.line([q, b], { color: C.gray, width: 1.5, dash: [3, 3] });
    plot.point(q[0], q[1], { color: C.gray, r: 4, label: 'x·a' });
    if (other.get()) {
      for (const [pn, col] of [[1, C.green], [Infinity, '#7b3f99']]) {
        const nrm = (v) => (pn === 1 ? Math.abs(v[0]) + Math.abs(v[1]) : Math.max(Math.abs(v[0]), Math.abs(v[1])));
        const t = argmin((s) => nrm([s * a[0] - b[0], s * a[1] - b[1]])), c = [t * a[0], t * a[1]], R = nrm([c[0] - b[0], c[1] - b[1]]);
        const ball = pn === 1 ? [[R, 0], [0, R], [-R, 0], [0, -R], [R, 0]] : [[R, R], [-R, R], [-R, -R], [R, -R], [R, R]];
        plot.line(ball.map(([u, v]) => [b[0] + u, b[1] + v]), { color: col, width: 1.5, fill: alpha(col, .08) });
        plot.point(c[0], c[1], { color: col, r: 4 });
      }
      plot.ellipse(b, [[1, 0], [0, 1]], Math.hypot(...r), { color: alpha(C.base, .6), width: 1.5 });
    }
    plot.line([p, b], { color: C.orange, width: 2, dash: [6, 4] });
    plot.arrow([0, 0], a, { color: C.black, width: 2, label: 'a' });
    plot.point(p[0], p[1], { color: C.base, r: 5, label: 'Ax̂ = Pb' });
    plot.point(b[0], b[1], { color: C.black, r: 5, label: 'b' });
    // residual length over x for the norms shown, with the slider value and x̂ marked
    const res = (s, pn) => { const u = s * a[0] - b[0], v = s * a[1] - b[1]; return pn === 2 ? Math.hypot(u, v) : pn === 1 ? Math.abs(u) + Math.abs(v) : Math.max(Math.abs(u), Math.abs(v)); };
    const series = [{ points: xgrid.map((s) => [s, res(s, 2)]), color: C.base }];
    if (other.get()) series.push({ points: xgrid.map((s) => [s, res(s, 1)]), color: C.green }, { points: xgrid.map((s) => [s, res(s, Infinity)]), color: '#7b3f99' });
    const top = Math.max(...series.flatMap((sr) => sr.points.map((pt) => pt[1]))) * 1.5 + 0.1;
    tr.update(series, { mark: x, xlim: [-1, 2], ylim: [0, top] });
    const e2 = res(x, 2), e2h = Math.hypot(...r);
    tr.plot.point(x, e2, { color: C.gray, r: 4 });
    if (xh >= -1 && xh <= 2) tr.plot.point(xh, e2h, { color: C.base, r: 5 });
    tr.plot.tag(-0.95, top * 0.97, `x̂ = ${fmt(xh, 3)}: ‖Ax̂ − b‖₂ = ${fmt(e2h, 3)}`, { size: 11, baseline: 'top', color: C.base });
    tr.plot.tag(-0.95, top * 0.84, `x = ${fmt(x, 3)}: ‖xa − b‖₂ = ${fmt(e2, 3)}`, { size: 11, baseline: 'top', color: C.gray });
    ui.readout.textContent = `aᵀ(Ax̂ − b) = ${fmt(a[0] * r[0] + a[1] * r[1])}  (residual ⊥ range)`;
  }
  draw();
}
