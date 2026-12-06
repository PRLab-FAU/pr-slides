// Least squares as a classifier (slides "Notes on Regression", "Linear Regression (cont.)",
// "Least Squares as a Classifier: Fits Targets, Not Decisions"): fit θ = (X^T X)^(-1) X^T y with rows (x_i, 1), y_i = ±1.
export function mount(el, PR) {
  const { C, Plot, layout, checkbox, select, button, fmt, alpha, column } = PR;
  const ui = layout(el, {
    title: 'Least squares fits the targets ±1, not the decisions',
    caption: 'Orange squares: y = −1, blue dots: y = +1 (1-D feature x). Blue line: the least-squares fit θ₁x + θ₀, dashed: its zero ' +
      'crossing = the decision boundary. Red ring: misclassified. Drag samples along x, click to add a sample of the selected class. ' +
      'Thin gray lines: the residuals. Bottom: the squared cost (θ₁xᵢ + θ₀ − yᵢ)² of every sample -- what least squares minimizes.',
  });
  const col = column(ui.stage);
  const plot = new Plot(col, { width: 470, height: 280, xlim: [-4, 19], ylim: [-1.8, 2.2], xlabel: 'x', ylabel: 'y, θ₁x+θ₀' });
  const cost = new Plot(col, { width: 470, height: 150, xlim: [-4, 19], ylim: [0, 1], xlabel: 'x', ylabel: 'squared cost' });
  // about four y ticks in the small plot
  const nice = ([a, b], n = 4) => { const raw = (b - a) / n, p = 10 ** Math.floor(Math.log10(raw)), st = [1, 2, 5, 10].map((q) => q * p).find((v) => v >= raw); const out = []; for (let t = Math.ceil(a / st) * st; t <= b + 1e-9; t += st) out.push(+t.toFixed(10)); return out; };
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
    data.forEach(([x, y]) => plot.line([[x, y], [x, a * x + b]], { color: C.gray, width: 1 }));
    data.forEach(([x, y]) => {
      const wrong = y * (a * x + b) <= 0; if (wrong) err++;
      plot.point(x, y, { color: y > 0 ? C.base : C.orange, shape: y > 0 ? 'o' : 's', ring: wrong ? C.red : null });
    });
    const sgn = (v) => (v < 0 ? '− ' : '+ ') + fmt(Math.abs(v));
    plot.tag(-4, 2.2, `θ₁x + θ₀ = ${fmt(a)}x ${sgn(b)}`, { baseline: 'top', color: C.base });
    if (isFinite(z) && z > -4 && z < 19) plot.tag(z, -1.8, `x = ${fmt(z)}`, { align: z > 15 ? 'right' : 'left', baseline: 'bottom' });
    plot.tag(19, 2.2, `misclassified: ${err}`, { align: 'right', baseline: 'top', color: err ? C.red : C.darkgreen });
    // squared cost per sample as stems over x
    const c2 = data.map(([x, y]) => (a * x + b - y) ** 2), top = Math.max(1, ...c2) * 1.3;
    cost.setLimits([-4, 19], [0, top]); cost.clear().axes({ yticks: nice([0, top]) });
    data.forEach(([x, y], i) => {
      const wrong = y * (a * x + b) <= 0;
      cost.line([[x, 0], [x, c2[i]]], { color: wrong ? C.red : y > 0 ? C.base : C.orange, width: 3 });
      cost.point(x, c2[i], { color: wrong ? C.red : y > 0 ? C.base : C.orange, shape: y > 0 ? 'o' : 's', r: 3 });
    });
    cost.tag(19, top, `total ${fmt(c2.reduce((s, v) => s + v, 0))}`, { align: 'right', baseline: 'top' });
    ui.readout.textContent = '';
  }
  reset(); draw();
}
