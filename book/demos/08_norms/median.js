// Chebyshev and L₁ regression with one unknown (slides "Chebyshev Linear Regression", "(cont.)" toy example,
// "Sum of Absolute Residuals"): residuals r_i(x) = x − b_i; L_∞ → midrange, L₁ → median, L₂ → mean.
export function mount(el, PR) {
  const { C, Plot, layout, button, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'One unknown, three norms: midrange, median, mean',
    caption: 'Black dots on the x-axis: the measurements bᵢ (drag them, click to add one). Gray V-shapes: |rᵢ(x)| = |x − bᵢ|. ' +
      'Left: the upper envelope max|rᵢ| (blue) and the feasible set of the LP in the (x, r) plane (shaded); its lowest point is the ' +
      'Chebyshev solution. Right: the sum Σ|rᵢ| (green) is lowest at the median; the L₂ solution (mean) is marked in orange.',
  });
  const opt = { width: 330, height: 300, xlim: [-1.5, 4.5], ylim: [-0.3, 5] };
  const L = new Plot(ui.stage, { ...opt, xlabel: 'x', ylabel: 'r' }), R = new Plot(ui.stage, { ...opt, ylim: [-0.4, 8], xlabel: 'x', ylabel: 'Σ|rᵢ|' });
  let b = [];
  function reset(v) { b = v.slice(); [L, R].forEach((P) => { P.draggables = []; b.forEach((_, i) => P.draggable(() => [b[i], 0], (x) => { b[i] = x; draw(); })); }); }
  button(ui.controls, 'Slide example b = (0, 1, 3)', () => { reset([0, 1, 3]); draw(); });
  button(ui.controls, 'Add an outlier at 4.2', () => { reset([...b, 4.2]); draw(); });
  [L, R].forEach((P) => P.onClick((x) => { reset([...b, x]); draw(); }));
  function draw() {
    const mx = (x) => Math.max(...b.map((v) => Math.abs(x - v))), sm = (x) => b.reduce((s, v) => s + Math.abs(x - v), 0);
    const mid = (Math.min(...b) + Math.max(...b)) / 2, s = [...b].sort((p, q) => p - q), n = s.length;
    const med = n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2, mean = b.reduce((p, q) => p + q, 0) / n;
    L.clear();
    L.field((x, r) => (r >= mx(x) ? alpha(C.base, .15) : null), 4);
    L.axes();
    b.forEach((v) => L.fn((x) => Math.abs(x - v), { color: C.gray, width: 1 }));
    L.fn(mx, { color: C.blue, width: 2.5 });
    L.point(mid, mx(mid), { color: C.red, label: `midrange ${fmt(mid)}` });
    b.forEach((v) => L.point(v, 0, { color: C.black, r: 4 }));
    R.clear(); R.axes();
    b.forEach((v) => R.fn((x) => Math.abs(x - v), { color: C.gray, width: 1 }));
    R.fn(sm, { color: C.green, width: 2.5 });
    R.point(med, sm(med), { color: C.red, label: `median ${fmt(med)}` });
    R.line([[mean, -0.4], [mean, 8]], { color: C.orange, width: 1.5, dash: [4, 4] });
    b.forEach((v) => R.point(v, 0, { color: C.black, r: 4 }));
    ui.readout.textContent = `b = (${b.map((v) => fmt(v, 2)).join(', ')}):  L_∞ → midrange ${fmt(mid)} (max|r| = ${fmt(mx(mid))}),  ` +
      `L₁ → median ${fmt(med)} (Σ|r| = ${fmt(sm(med))}),  L₂ → mean ${fmt(mean)}` + (n % 2 ? '' : '  (even count: every x between the two middle values is optimal for L₁)');
  }
  reset([0, 1, 3]); draw();
}
