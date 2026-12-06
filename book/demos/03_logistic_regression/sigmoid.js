// The sigmoid at a glance (slides "Posteriors and the Logistic Function", "The Sigmoid Function at a Glance",
// "Posteriors and the Logistic Function (cont.)" with g(ax) for a = 1..4): steepness a, derivative g' = g(1 - g),
// symmetry g(-x) = 1 - g(x), step function as the limit a -> infinity.
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, fmt, sigmoid } = PR;
  const ui = layout(el, {
    title: 'The logistic (sigmoid) function g(ax) = 1 / (1 + e^(−ax))',
    caption: 'Blue: g(ax); orange: its derivative a·g(ax)(1 − g(ax)); gray: g(x) for a = 1 as reference; dashed: the step ' +
      'function. Drag the black point along the curve; the slider changes the steepness a.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 300, xlim: [-6, 6], ylim: [-0.05, 1.1], xlabel: 'x', ylabel: 'g(ax)' });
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
    const gx = g(x0);
    plot.line([[x0, 0], [x0, gx]], { color: C.gray, width: 1, dash: [3, 3] });
    plot.point(-x0, g(-x0), { color: C.gray, r: 4 });
    plot.point(x0, gx, { color: C.black, r: 6, label: 'x' });
    ui.readout.textContent = `x = ${fmt(x0)}:  g(ax) = ${fmt(gx, 4)},  g(−ax) = ${fmt(g(-x0), 4)} = 1 − g(ax),  ` +
      `slope a·g(1−g) = ${fmt(s * gx * (1 - gx), 3)} (max a/4 = ${fmt(s / 4)} at x = 0),  logit log(g/(1−g)) = ${fmt(Math.log(gx / (1 - gx)), 4)} = a·x`;
  }
  draw();
}
