// The sigmoid at a glance (slides "Posteriors and the Logistic Function", "The Sigmoid Function at a Glance",
// "Posteriors and the Logistic Function (cont.)" with g(ax) for a = 1..4): steepness a, derivative g' = g(1 - g),
// symmetry g(-x) = 1 - g(x), step function as the limit a -> infinity.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, fmt, sigmoid, bars, column } = PR;
  const ui = layout(el, {
    title: 'The logistic (sigmoid) function g(ax) = 1 / (1 + e^(−ax))',
    caption: 'Blue: g(ax); orange: its derivative a·g(ax)(1 − g(ax)); gray: g(x) for a = 1 as reference; dashed: the step ' +
      'function. Drag the black point along the curve (thin black: its tangent); the slider changes the steepness a. Right: ' +
      'g(ax) and g(−ax) at the point and their sum 1, the slope a·g(1 − g) at the point and its maximum a/4 at x = 0.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 300, xlim: [-6, 6], ylim: [-0.05, 1.1], xlabel: 'x', ylabel: 'g(ax)' });
  const col = column(ui.stage);
  const vals = bars(col, { width: 300, height: 200, ylabel: 'value at x' });
  let x0 = 1;
  const a = slider(ui.controls, 'steepness a', { min: 0.25, max: 10, step: 0.25, value: 1 }, draw);
  const showD = checkbox(ui.controls, "show g'", true, draw);
  const showStep = checkbox(ui.controls, 'show step function', true, draw);
  plot.draggable(() => [x0, sigmoid(a.get() * x0)], (x) => { x0 = x; draw(); });
  function draw() {
    const s = a.get(), g = (x) => sigmoid(s * x);
    plot.clear().axes({ origin: true });
    plot.hyperplane([0, 1], -0.5, { color: C.lightgray, width: 1, dash: [4, 4] });
    if (showStep.get()) plot.line([[-6, 0], [0, 0], [0, 1], [6, 1]], { color: C.gray, width: 1.5, dash: [6, 4] });
    if (s !== 1) plot.fn(sigmoid, { color: C.lightgray, width: 2 });
    if (showD.get()) plot.fn((x) => s * g(x) * (1 - g(x)), { color: C.orange, width: 2.5 });
    plot.fn(g, { color: C.base, width: 3 });
    plot.point(0, 0.5, { color: C.black, r: 3, label: 'g(0) = 1/2' });
    const gx = g(x0), sl = s * gx * (1 - gx);
    plot.line([[x0, 0], [x0, gx]], { color: C.gray, width: 1, dash: [3, 3] });
    const dx = 0.8 / Math.max(1, Math.sqrt(s));   // short tangent piece at the point
    plot.line([[x0 - dx, gx - sl * dx], [x0 + dx, gx + sl * dx]], { color: C.black, width: 1.5 });
    plot.point(-x0, g(-x0), { color: C.gray, r: 4 });
    plot.point(x0, gx, { color: C.black, r: 6 });
    // value tags beside the two points: away from the y axis, but towards the centre near the plot edges
    const side = (x) => ((x >= 0) === (Math.abs(x) < 3.5) ? { x: x + 0.3, align: 'left' } : { x: x - 0.3, align: 'right' });
    const s1 = side(x0), s2 = side(-x0);
    plot.tag(s1.x, Math.min(gx, 0.95) - 0.08, `g(ax) = ${fmt(gx, 3)}`, { size: 11, align: s1.align });
    plot.tag(s2.x, Math.max(g(-x0), 0.1) + 0.08, `g(−ax) = ${fmt(g(-x0), 3)}`, { size: 11, color: C.gray, align: s2.align });
    vals.update([
      { label: 'g(ax)', value: gx, color: C.base },
      { label: 'g(−ax)', value: g(-x0), color: C.gray },
      { label: 'sum', parts: [[gx, C.base], [1 - gx, C.gray]] },
      { label: "slope", sub: 'a·g(1−g)', value: sl, color: C.orange },
      { label: 'max a/4', value: s / 4, color: C.lightgray },
    ]);
    ui.readout.textContent = `logit log(g/(1−g)) = ${fmt(Math.log(gx / (1 - gx)), 4)} = a·x`;
  }
  draw();
}
