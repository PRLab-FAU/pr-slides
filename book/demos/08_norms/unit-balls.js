// Unit balls (slides "Unit Balls", "Unit Balls (cont.)" summary, "Why L_0.5 Is Not a Norm"):
// B = {x : ‖x‖_p ≤ 1}; for p < 1 the ball is not convex and the triangle inequality fails.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha, column, bars, trace, linspace } = PR;
  const ui = layout(el, {
    title: 'Unit balls of the L_p "norms" from p = ∞ down to p = 0',
    caption: 'Shaded: the unit ball of the chosen p; gray dashed: the L₁, L₂ and L_∞ balls for reference. Drag x: the blue dashed ' +
      'curve is the ball scaled by ‖x‖_p, i.e. the ball that just reaches x. Red/green: the chord between e₁ and e₂ and its midpoint -- ' +
      'it leaves the ball exactly when the ball is not convex. Right, top: the length of the midpoint (½, ½) over p (dot: current p); ' +
      'above the dashed line 1 the ball is not convex. Right, bottom: the triangle inequality ‖e₁ + e₂‖ ≤ ‖e₁‖ + ‖e₂‖ = 2 as bars.',
  });
  const plot = new Plot(ui.stage, { width: 420, height: 400, xlim: [-1.8, 1.8], ylim: [-1.8, 1.8], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const tm = trace(col, { width: 300, height: 190, xlabel: 'p', ylabel: '‖(½, ½)‖_p' });
  const bt = bars(col, { width: 300, height: 170, ylabel: 'length', ymax: 5 });
  const midCurve = linspace(0.25, 8, 156).map((q) => [q, 0.5 * Math.pow(2, 1 / q)]).filter((pt) => pt[1] <= 4.3);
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
    plot.tag(x[0] + 0.12, x[1] - 0.2, `‖x‖ = ${fmt(norm(x), 3)}`, { size: 11, color: C.red });
    plot.tag(-1.75, 1.7, `p = ${name()}`, { size: 13, baseline: 'top' });
    // length of the midpoint over p, current p marked (p = ∞ at the right end, L₀ not on this curve)
    const pm = mode === 'inf' ? 8 : mode === 'zero' ? null : p.get();
    tm.update([{ points: midCurve, color: C.base }], { mark: pm, xlim: [0, 8], ylim: [0, 4.3] });
    tm.plot.line([[0, 1], [8, 1]], { color: C.black, width: 1, dash: [4, 3] });
    if (pm !== null) tm.plot.point(pm, Math.min(mid, 4.25), { color: convex ? C.green : C.red, r: 5 });
    tm.plot.tag(7.8, 4.1, mode === 'zero' ? 'L₀: ‖(½, ½)‖₀ = 2' : `‖(½, ½)‖ = ${fmt(mid, 3)}`, { size: 11, align: 'right', baseline: 'top', color: convex ? C.darkgreen : C.red });
    const e12 = norm([1, 1]), ok = e12 <= 2 + 1e-9;
    bt.update([
      { label: '‖e₁ + e₂‖', value: e12, color: ok ? C.green : C.red },
      { label: '‖e₁‖ + ‖e₂‖', value: 2, color: C.gray },
    ]);
    bt.plot.tag(1, 4.85, ok ? 'triangle inequality holds' : 'triangle inequality fails', { size: 11, align: 'center', baseline: 'top', color: ok ? C.darkgreen : C.red });
    ui.readout.textContent = mode === 'zero' ? '‖2x‖₀ = ‖x‖₀: L₀ is not homogeneous either' : '';
  }
  draw();
}
