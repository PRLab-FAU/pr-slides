// Soft thresholding vs. shrinkage (slides "Soft Thresholding vs. Shrinkage" and "(cont.)"): orthonormal design, one
// coefficient: f(x) = ½(x − x̂_LS)² + penalty(x). Ridge: x̂ = x̂_LS/(1 + λ); lasso: x̂ = sign(x̂_LS) max(|x̂_LS| − λ, 0).
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt } = PR;
  const ui = layout(el, {
    title: 'Ridge shrinks, the lasso soft-thresholds',
    caption: 'Left: the objective f(x) = ½(x − x̂_LS)² + penalty for ridge (blue, penalty λx²/2) and lasso (orange, penalty λ|x|) with ' +
      'their minima. The lasso curve has a kink at 0. Right: the regularized value as a function of x̂_LS (gray dashed: no ' +
      'regularization); the dots mark the current x̂_LS.',
  });
  const A = new Plot(ui.stage, { width: 330, height: 300, xlim: [-2, 2.5], ylim: [0, 2.5], xlabel: 'x', ylabel: 'f(x)' });
  const B = new Plot(ui.stage, { width: 330, height: 300, xlim: [-2, 2], ylim: [-2, 2], equal: true, xlabel: 'x̂_LS', ylabel: 'x̂' });
  const xls = slider(ui.controls, 'x̂_LS', { min: -2, max: 2, step: 0.01, value: 1.5 }, draw);
  const lam = slider(ui.controls, 'λ', { min: 0, max: 1.5, step: 0.01, value: 0.5 }, draw);
  const soft = (v, l) => Math.sign(v) * Math.max(Math.abs(v) - l, 0);
  function draw() {
    const v = xls.get(), l = lam.get(), xr = v / (1 + l), xl = soft(v, l);
    const fr = (x) => 0.5 * (x - v) ** 2 + 0.5 * l * x * x, fl = (x) => 0.5 * (x - v) ** 2 + l * Math.abs(x);
    A.clear(); A.axes({ origin: true });
    A.fn(fr, { color: C.base, width: 2.5 });
    A.fn(fl, { color: C.orange, width: 2.5 });
    A.point(xr, fr(xr), { color: C.base, label: `ridge ${fmt(xr)}` });
    A.point(xl, fl(xl), { color: C.orange, shape: 's', label: `lasso ${fmt(xl)}` });
    A.line([[v, 0], [v, 0.15]], { color: C.black, width: 2 });
    B.clear(); B.axes({ origin: true });
    B.line([[-l, 0], [l, 0]], { color: 'rgba(232,119,34,0.25)', width: 10 });
    B.fn((x) => x, { color: C.gray, width: 1.5, dash: [5, 4] });
    B.fn((x) => x / (1 + l), { color: C.base, width: 2.5 });
    B.fn((x) => soft(x, l), { color: C.orange, width: 2.5 });
    B.point(v, xr, { color: C.base }); B.point(v, xl, { color: C.orange, shape: 's' });
    B.tag(-1.9, 1.9, `ridge x̂ = x̂_LS/(1+λ) = ${fmt(xr, 3)}`, { size: 11, baseline: 'top', color: C.base });
    B.tag(-1.9, 1.55, `lasso x̂ = ${fmt(xl, 3)}`, { size: 11, baseline: 'top', color: C.orange });
    ui.readout.textContent = Math.abs(v) <= l ? 'lasso: |x̂_LS| ≤ λ, the minimum sits in the kink, exactly 0' : `lasso: x̂ = x̂_LS ${v > 0 ? '−' : '+'} λ`;
  }
  draw();
}
