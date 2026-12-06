// Convexity: the chord test, the tangent test, the curvature test and Jensen's inequality
// (slides "Convexity", "Convexity (cont.)", Geek Breaks "Spotting convexity (1/4)-(4/4)").
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, checkbox, fmt, linspace, alpha, column } = PR;
  const ui = layout(el, {
    title: 'Is the chord above the graph?',
    caption: 'Drag the two blue points x and y along the graph. Blue: the chord; the vertical segment at θx + (1 − θ)y is the gap ' +
      'θf(x) + (1 − θ)f(y) − f(θx + (1 − θ)y): orange if ≥ 0, red if the chord dips below the graph. Green dot: global minimum, ' +
      'orange dot: other local minima. Optional: the tangent at x (tangent test) and the regions with f″ < 0 (curvature test). ' +
      'Right: the gap for every θ between 0 and 1 (red where negative); the dashed line marks the chosen θ.',
  });
  const F = {
    par: { name: '0.3x² + 0.2x + 1', f: (x) => 0.3 * x * x + 0.2 * x + 1, d: [-3, 3], x: -2.5, y: 2 },
    quart: { name: 'x⁴ − 3x² + x', f: (x) => x ** 4 - 3 * x * x + x, d: [-2, 2], x: -1, y: 1 },
    hinge: { name: 'max(0, 1 − x)  (hinge)', f: (x) => Math.max(0, 1 - x), d: [-1.5, 3], x: -1, y: 2.5 },
    soft: { name: '√(1 + x²)', f: (x) => Math.sqrt(1 + x * x), d: [-3, 3], x: -2.5, y: 1 },
    min2: { name: 'min((x+1.5)², (x−1.5)²)', f: (x) => Math.min((x + 1.5) ** 2, (x - 1.5) ** 2), d: [-3, 3], x: -1.5, y: 1.5 },
    log: { name: 'log x  (concave, Jensen)', f: Math.log, d: [0.5, 3.5], x: 1, y: 3 },
  };
  const fs = select(ui.controls, 'f(x)', Object.entries(F).map(([k, v]) => [k, v.name]), 'quart', reset); fs.set('quart');
  const th = slider(ui.controls, 'θ', { min: 0, max: 1, step: 0.01, value: 0.4 }, draw);
  const tan = checkbox(ui.controls, 'tangent at x', false, draw);
  const curv = checkbox(ui.controls, 'shade f″ < 0', false, draw);
  const plot = new Plot(ui.stage, { width: 460, height: 320, xlim: [-2, 2], ylim: [-4, 3], xlabel: 'x', ylabel: 'f(x)' });
  const gp = new Plot(column(ui.stage), { width: 300, height: 200, xlim: [0, 1], ylim: [-1, 1], xlabel: 'θ', ylabel: 'gap' });
  let px = -1, py = 1;
  const cur = () => F[fs.get()];
  plot.draggable(() => [px, cur().f(px)], (x) => { px = x; draw(); });
  plot.draggable(() => [py, cur().f(py)], (x) => { py = x; draw(); });
  function reset() {
    const c = cur(), xs = linspace(c.d[0], c.d[1], 400), ys = xs.map(c.f);
    const lo = Math.min(...ys), hi = Math.max(...ys), pad = 0.1 * (hi - lo);
    plot.setLimits(c.d, [lo - pad, hi + pad]);
    px = c.x; py = c.y; draw();
  }
  const d2 = (f, x, h = 1e-3) => (f(x + h) - 2 * f(x) + f(x - h)) / (h * h);
  function draw() {
    const c = cur(), f = c.f, t = th.get(), [a, b] = c.d;
    plot.clear();
    if (curv.get()) plot.field((x) => (d2(f, x) < -1e-6 ? 'rgba(200,16,46,.10)' : null), 4);
    plot.axes();
    plot.fn(f, { color: C.black, width: 2.5 }, 500);
    // local minima on a grid (global: green)
    const xs = linspace(a, b, 801), ys = xs.map(f);
    let gi = 0; ys.forEach((v, i) => { if (v < ys[gi]) gi = i; });
    for (let i = 1; i < xs.length - 1; i++) if (ys[i] < ys[i - 1] && ys[i] <= ys[i + 1] && i !== gi) plot.point(xs[i], ys[i], { color: C.orange, r: 5 });
    plot.point(xs[gi], ys[gi], { color: C.green, r: 6 });
    if (tan.get()) {
      const h = 1e-5, s = (f(px + h) - f(px - h)) / (2 * h);
      plot.fn((x) => f(px) + s * (x - px), { color: C.orange, width: 1.5, dash: [6, 4] });
    }
    const xm = t * px + (1 - t) * py, chord = t * f(px) + (1 - t) * f(py), gap = chord - f(xm);
    plot.line([[px, f(px)], [py, f(py)]], { color: C.base, width: 2 });
    plot.line([[xm, f(xm)], [xm, chord]], { color: gap >= -1e-12 ? C.orange : C.red, width: 4 });
    plot.point(xm, f(xm), { color: gap >= -1e-12 ? C.orange : C.red, r: 4 });
    plot.tag(xm, chord, `gap ${fmt(gap)}`, { align: xm > (a + b) / 2 ? 'right' : 'left', baseline: 'bottom', color: gap >= -1e-12 ? C.black : C.red, size: 10 });
    plot.point(px, f(px), { color: C.base, r: 7, label: 'x' });
    plot.point(py, f(py), { color: C.base, r: 7, label: 'y' });
    // worst chord on a coarse grid of pairs: is f convex on the shown range?
    let worst = Infinity;
    const g = linspace(a, b, 41);
    for (const u of g) for (const v of g) for (const s of [0.25, 0.5, 0.75]) worst = Math.min(worst, s * f(u) + (1 - s) * f(v) - f(s * u + (1 - s) * v));
    const convex = worst > -1e-9;
    if (fs.get() === 'log') plot.tag(plot.xlim[1], plot.ylim[0], `E[log x] = ${fmt(chord)} ≤ log E[x] = ${fmt(f(xm))}`, { align: 'right', baseline: 'bottom' });
    // gap(θ) for all θ in [0, 1]
    const thetas = linspace(0, 1, 101), gaps = thetas.map((s) => s * f(px) + (1 - s) * f(py) - f(s * px + (1 - s) * py));
    const gmax = Math.max(...gaps.map(Math.abs), 1e-3) * 1.3;
    gp.setLimits([0, 1], [-gmax, gmax]);
    gp.clear();
    for (let i = 0; i < 100; i++) {
      const col = gaps[i] + gaps[i + 1] >= 0 ? alpha(C.orange, 0.35) : alpha(C.red, 0.4);
      gp.line([[thetas[i], 0], [thetas[i], gaps[i]], [thetas[i + 1], gaps[i + 1]], [thetas[i + 1], 0]], { color: col, width: 0, fill: col });
    }
    gp.axes();
    gp.line([[0, 0], [1, 0]], { color: C.gray, width: 1 });
    gp.line(thetas.map((s, i) => [s, gaps[i]]), { color: C.black, width: 2 });
    gp.line([[t, -gmax], [t, gmax]], { color: C.black, width: 1, dash: [3, 3] });
    gp.point(t, gap, { color: gap >= -1e-12 ? C.orange : C.red, r: 4 });
    gp.tag(1, gmax, `min gap ${fmt(Math.min(...gaps))}`, { align: 'right', baseline: 'top', size: 10 });
    ui.readout.textContent = convex ? 'no chord below the graph found: convex on this range' : 'some chords run below the graph: not convex';
  }
  reset();
}
