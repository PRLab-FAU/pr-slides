// Unit balls (slides "Unit Balls", "Unit Balls (cont.)" summary, "Why L_0.5 Is Not a Norm"):
// B = {x : ‖x‖_p ≤ 1}; for p < 1 the ball is not convex and the triangle inequality fails.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Unit balls of the L_p "norms" from p = ∞ down to p = 0',
    caption: 'Shaded: the unit ball of the chosen p; gray dashed: the L₁, L₂ and L_∞ balls for reference. Drag x: the blue dashed ' +
      'curve is the ball scaled by ‖x‖_p, i.e. the ball that just reaches x. Red/green: the chord between e₁ and e₂ and its midpoint -- ' +
      'it leaves the ball exactly when the ball is not convex.',
  });
  const plot = new Plot(ui.stage, { width: 420, height: 400, xlim: [-1.8, 1.8], ylim: [-1.8, 1.8], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  let mode = 'p', x = [0.9, 0.6];
  const p = slider(ui.controls, 'p', { min: 0.25, max: 8, step: 0.05, value: 1 }, () => { mode = 'p'; draw(); });
  button(ui.controls, 'p = ∞', () => { mode = 'inf'; draw(); });
  button(ui.controls, 'L₀', () => { mode = 'zero'; draw(); });
  plot.draggable(() => x, (a, b) => { x = [a, b]; draw(); });
  const lp = (v, q) => Math.pow(Math.pow(Math.abs(v[0]), q) + Math.pow(Math.abs(v[1]), q), 1 / q);
  const norm = (v) => mode === 'inf' ? Math.max(Math.abs(v[0]), Math.abs(v[1])) : mode === 'zero' ? (v[0] !== 0) + (v[1] !== 0) : lp(v, p.get());
  const name = () => mode === 'inf' ? '∞' : mode === 'zero' ? '0' : fmt(p.get());
  function draw() {
    plot.clear();
    if (mode !== 'zero') plot.field((a, b) => (norm([a, b]) <= 1 ? alpha(C.base, .25) : null), 4);
    plot.axes({ origin: true, grid: false });
    for (const q of [1, 2, 8]) plot.contour((a, b) => (q === 8 ? Math.max(Math.abs(a), Math.abs(b)) : lp([a, b], q)), 1, { color: alpha(C.gray, .7), width: 1, dash: [3, 3], n: 90 });
    if (mode === 'zero') {   // {x : ‖x‖₀ ≤ 1} = the two coordinate axes (unbounded)
      plot.line([[-2, 0], [2, 0]], { color: C.base, width: 4 }); plot.line([[0, -2], [0, 2]], { color: C.base, width: 4 });
    } else {
      plot.contour((a, b) => norm([a, b]), 1, { color: C.base, width: 2.5, n: 160 });
      const nx = norm(x);
      if (nx > 0.05) plot.contour((a, b) => norm([a, b]), nx, { color: C.blue, width: 1.5, dash: [5, 4], n: 160 });
    }
    const mid = norm([0.5, 0.5]), convex = mid <= 1 + 1e-9;
    plot.line([[1, 0], [0, 1]], { color: convex ? C.green : C.red, width: 2 });
    plot.point(0.5, 0.5, { color: convex ? C.green : C.red, r: 4 });
    plot.point(1, 0, { color: C.black, r: 3, label: 'e₁' }); plot.point(0, 1, { color: C.black, r: 3, label: 'e₂' });
    plot.point(x[0], x[1], { color: C.red, r: 5, label: 'x' });
    const e12 = norm([1, 1]);
    ui.readout.textContent = `p = ${name()}:  ‖x‖ = ${fmt(norm(x))}   midpoint ‖(½, ½)‖ = ${fmt(mid)} ${convex ? '≤ 1 (chord inside)' : '> 1 (chord leaves the ball)'}   ` +
      `triangle inequality ‖e₁+e₂‖ = ${fmt(e12)} ${e12 <= 2 + 1e-9 ? '≤' : '>'} ‖e₁‖+‖e₂‖ = 2` +
      (mode === 'zero' ? '   -- and ‖2x‖₀ = ‖x‖₀: not homogeneous' : '');
  }
  draw();
}
