// Chebyshev and L₁ regression with one unknown (slides "Chebyshev Linear Regression", "(cont.)" toy example,
// "Sum of Absolute Residuals"): residuals r_i(x) = x − b_i; L_∞ → midrange, L₁ → median, L₂ → mean.
export function mount(el, PR) {
  const { C, Plot, layout, button, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'One unknown, three norms: midrange, median, mean',
    caption: 'Black dots on the x-axis: the measurements bᵢ (drag them, click to add one). Gray V-shapes: |rᵢ(x)| = |x − bᵢ|. ' +
      'Left: the upper envelope max|rᵢ| (blue) and the feasible set of the LP in the (x, r) plane (shaded); its lowest point is the ' +
      'Chebyshev solution. Right: the sum Σ|rᵢ| (green) is lowest at the median; the L₂ solution (mean) is marked in orange. ' +
      'The minima and their values are written at the top.',
  });
  const opt = { width: 340, height: 320, xlim: [-1.5, 4.5], ylim: [-0.3, 6] };
  const L = new Plot(ui.stage, { ...opt, xlabel: 'x', ylabel: 'r' }), R = new Plot(ui.stage, { ...opt, ylim: [-0.4, 10], xlabel: 'x', ylabel: 'Σ|rᵢ|' });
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
    L.point(mid, mx(mid), { color: C.red });
    L.tag(1.5, 5.85, `L_∞ → midrange ${fmt(mid, 3)}`, { size: 11, align: 'center', baseline: 'top', color: C.red });
    L.tag(1.5, 5.25, `max|rᵢ| = ${fmt(mx(mid), 3)}`, { size: 11, align: 'center', baseline: 'top', color: C.blue });
    b.forEach((v) => L.point(v, 0, { color: C.black, r: 4 }));
    R.clear(); R.axes();
    b.forEach((v) => R.fn((x) => Math.abs(x - v), { color: C.gray, width: 1 }));
    R.fn(sm, { color: C.green, width: 2.5 });
    R.point(med, sm(med), { color: C.red });
    R.tag(1.5, 9.8, `L₁ → median ${fmt(med, 3)}`, { size: 11, align: 'center', baseline: 'top', color: C.red });
    R.tag(1.5, 9.0, `Σ|rᵢ| = ${fmt(sm(med), 3)}`, { size: 11, align: 'center', baseline: 'top', color: C.green });
    R.tag(1.5, 8.2, `L₂ → mean ${fmt(mean, 3)}`, { size: 11, align: 'center', baseline: 'top', color: C.orange });
    R.line([[mean, -0.4], [mean, 10]], { color: C.orange, width: 1.5, dash: [4, 4] });
    b.forEach((v) => R.point(v, 0, { color: C.black, r: 4 }));
    ui.readout.textContent = n % 2 ? '' : 'Even count: every x between the two middle values is optimal for L₁';
  }
  reset([0, 1, 3]); draw();
}
