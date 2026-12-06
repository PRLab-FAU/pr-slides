// Least squares as a classifier (slides "Notes on Regression", "Linear Regression (cont.)",
// "Least Squares as a Classifier: Fits Targets, Not Decisions"): fit θ = (X^T X)^(-1) X^T y with rows (x_i, 1), y_i = ±1.
export function mount(el, PR) {
  const { C, Plot, layout, checkbox, select, button, fmt } = PR;
  const ui = layout(el, {
    title: 'Least squares fits the targets ±1, not the decisions',
    caption: 'Orange squares: y = −1, blue dots: y = +1 (1-D feature x). Blue line: the least-squares fit θ₁x + θ₀, dashed: its zero ' +
      'crossing = the decision boundary. Red ring: misclassified. Drag samples along x, click to add a sample of the selected class.',
  });
  const plot = new Plot(ui.stage, { width: 600, height: 300, xlim: [-4, 19], ylim: [-1.8, 2.2], xlabel: 'x', ylabel: 'y, θ₁x+θ₀' });
  const BASE = [[-3, -1], [-2.5, -1], [-2, -1], [-1.5, -1], [-1, -1], [1, 1], [1.5, 1], [2, 1], [2.5, 1], [3, 1]];
  const FAR = [[15, 1], [16, 1], [17, 1], [18, 1]];
  let data = [];
  function reset() {
    data = BASE.map((p) => [...p]).concat(far.get() ? FAR.map((p) => [...p]) : []);
    plot.draggables = [];
    data.forEach((_, i) => plot.draggable(() => data[i], (x) => { data[i][0] = x; draw(); }));
  }
  const far = checkbox(ui.controls, 'add four "easy" samples at x = 15 … 18', false, () => { reset(); draw(); });
  const cls = select(ui.controls, 'add class', [['1', 'y = +1 (blue)'], ['-1', 'y = −1 (orange)']], '1');
  button(ui.controls, 'Reset', () => { reset(); draw(); });
  plot.onClick((x) => { data.push([x, +cls.get()]); const i = data.length - 1; plot.draggable(() => data[i], (u) => { data[i][0] = u; draw(); }); draw(); });
  function fit() {   // normal equations for θ = (θ₁, θ₀)
    let sxx = 0, sx = 0, sxy = 0, sy = 0; const m = data.length;
    for (const [x, y] of data) { sxx += x * x; sx += x; sxy += x * y; sy += y; }
    const det = sxx * m - sx * sx;
    return [(m * sxy - sx * sy) / det, (sxx * sy - sx * sxy) / det];
  }
  function draw() {
    const [a, b] = fit();
    plot.clear(); plot.axes({ origin: true });
    plot.fn((x) => a * x + b, { color: C.base, width: 2.5 });
    const z = -b / a;
    if (isFinite(z)) plot.line([[z, -1.8], [z, 2.2]], { color: C.black, width: 1.5, dash: [5, 4] });
    let err = 0;
    data.forEach(([x, y]) => {
      const wrong = y * (a * x + b) <= 0; if (wrong) err++;
      plot.point(x, y, { color: y > 0 ? C.base : C.orange, shape: y > 0 ? 'o' : 's', ring: wrong ? C.red : null });
    });
    ui.readout.textContent = `θ₁ = ${fmt(a)}, θ₀ = ${fmt(b)}, zero crossing x = ${fmt(z)}, misclassified: ${err}   ` +
      `(squared cost of the sample at x = 18: (θ₁·18 + θ₀ − 1)² = ${fmt((a * 18 + b - 1) ** 2)})`;
  }
  reset(); draw();
}
