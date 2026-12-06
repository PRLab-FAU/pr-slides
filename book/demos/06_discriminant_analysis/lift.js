// Lifting separates (Geek Break "Lift, then compress (1/2)"): 1-D data, class A near 0, class B on both sides.
// No threshold on x separates them; after phi(x) = (x, x^2) the straight line x^2 = 1.6 does.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, rng, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Lift φ(x) = (x, x²): a straight line separates the classes',
    caption: 'Blue dots: class A, orange squares: class B. Bottom row: the original 1-D feature x. With “lift” the ' +
      'samples move up onto the parabola; green: the linear boundary x² = t in the lifted space.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 330, xlim: [-3, 3], ylim: [-1.2, 6.5], xlabel: 'x', ylabel: 'x²' });
  const lift = checkbox(ui.controls, 'lift', true, draw);
  const t = slider(ui.controls, 'threshold t', { min: 0, max: 6, step: 0.05, value: 1.6 }, draw);
  const k = slider(ui.controls, 'features k (curse)', { min: 1, max: 12, step: 1, value: 2 }, draw);
  const g = rng(5);
  const A = Array.from({ length: 25 }, () => g.normal(0, 0.5));
  const B = Array.from({ length: 25 }, () => (g() < 0.5 ? -1 : 1) * g.normal(2, 0.4));
  // best single threshold on x (either direction) in 1-D
  const xs = [...A, ...B].sort((a, b) => a - b), cand = [xs[0] - 1, ...xs.map((v, i) => (v + (xs[i + 1] ?? v + 2)) / 2)];
  let best1 = Infinity;
  for (const c of cand) {
    const e = A.filter((v) => v > c).length + B.filter((v) => v <= c).length;
    best1 = Math.min(best1, e, 50 - e);
  }
  function draw() {
    const L = lift.get(), T = t.get();
    plot.clear();
    if (L) plot.field((x, y) => (y >= 0 ? alpha(y < T ? C.base : C.orange, 0.12) : null), 6);
    plot.axes({ grid: false });
    plot.line([[-3, -0.6], [3, -0.6]], { color: C.lightgray, width: 1 });
    A.forEach((v) => plot.point(v, -0.6, { color: C.base, r: 3.5 }));
    B.forEach((v) => plot.point(v, -0.6, { color: C.orange, shape: 's', r: 3.5 }));
    let err = '';
    if (L) {
      plot.fn((x) => x * x, { color: C.lightgray, width: 1.5 });
      A.forEach((v) => plot.point(v, v * v, { color: C.base, r: 4 }));
      B.forEach((v) => plot.point(v, v * v, { color: C.orange, shape: 's', r: 4 }));
      plot.line([[-3, T], [3, T]], { color: C.darkgreen, width: 2.5 });
      const e = A.filter((v) => v * v >= T).length + B.filter((v) => v * v < T).length;
      err = `lifted, x² = ${fmt(T)}: ${e} of 50 errors`;
    } else err = 'lift off: only the 1-D feature x';
    ui.readout.textContent = `${err};  best single threshold on x: ${best1} of 50 errors  --  ` +
      `10 bins per feature, k = ${k.get()} features: 10^${k.get()} = ${Math.pow(10, k.get()).toLocaleString("en")} cells to fill with training samples`;
  }
  draw();
}
