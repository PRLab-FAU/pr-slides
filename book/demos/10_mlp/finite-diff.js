// Gradients by wiggling (Geek Breaks "Gradients by wiggling? (1/2) Finite differences" and "(2/2) Backpropagation is cheap").
// Network of "Backpropagation by Hand": compare (eps(w + h) - eps(w)) / h with the exact backpropagation derivative.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, checkbox, sigmoid, fmt, bars, column } = PR;
  const ui = layout(el, {
    title: 'Finite differences vs. the exact gradient',
    caption: 'Network, input x = (1, 0) and target t = 1 of “Backpropagation by Hand”. The curve shows the absolute error of ' +
      'the finite difference against the exact derivative −δⱼ yᵢ from backpropagation, for steps h = 10⁻¹ … 10⁻¹⁶ ' +
      '(computed live in double precision). The black dot marks the step chosen with the slider, the green ring the best h. ' +
      'Right: forward passes needed for the gradient of all N = 6 weights.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 300, xlim: [0.5, 16.5], ylim: [-13, 1.5], xlabel: '−log₁₀ h', ylabel: 'log₁₀ |error|' });
  const cost = bars(column(ui.stage), { width: 300, height: 170, ylabel: 'forward passes', ymax: 15, format: (v) => v.toFixed(0) });
  const names = [['w11', 'w₁₁⁽¹⁾ (x₁ → y₁)'], ['w12', 'w₁₂⁽¹⁾ (x₁ → y₂)'], ['w21', 'w₂₁⁽¹⁾ (x₂ → y₁)'], ['w22', 'w₂₂⁽¹⁾ (x₂ → y₂)'], ['v1', 'w₁₁⁽²⁾ (y₁ → out)'], ['v2', 'w₂₁⁽²⁾ (y₂ → out)']];
  const which = select(ui.controls, 'weight', names, 'w11', draw); which.set('w11');
  const lh = slider(ui.controls, '−log₁₀ h', { min: 1, max: 16, step: 1, value: 8 }, draw);
  const central = checkbox(ui.controls, 'central difference (ε(w+h) − ε(w−h)) / 2h', false, draw);
  const x = [1, 0], t = 1;
  const base = { w11: 0.5, w12: -0.5, w21: 0.5, w22: 0.5, v1: 1, v2: -1 };
  function err(P) {
    const y1 = sigmoid(x[0] * P.w11 + x[1] * P.w21), y2 = sigmoid(x[0] * P.w12 + x[1] * P.w22);
    const y = sigmoid(y1 * P.v1 + y2 * P.v2);
    return 0.5 * (t - y) ** 2;
  }
  function exact(name) {     // backpropagation: d eps / d w_ij = -delta_j y_i
    const P = base, y1 = sigmoid(P.w11), y2 = sigmoid(P.w12), y = sigmoid(y1 * P.v1 + y2 * P.v2);
    const d2 = (t - y) * y * (1 - y), d1 = [y1 * (1 - y1) * P.v1 * d2, y2 * (1 - y2) * P.v2 * d2];
    return { w11: -d1[0] * x[0], w12: -d1[1] * x[0], w21: -d1[0] * x[1], w22: -d1[1] * x[1], v1: -d2 * y1, v2: -d2 * y2 }[name];
  }
  function fd(name, h) {
    const plus = { ...base, [name]: base[name] + h }, minus = { ...base, [name]: base[name] - h };
    return central.get() ? (err(plus) - err(minus)) / (2 * h) : (err(plus) - err(base)) / h;
  }
  function draw() {
    const name = which.get(), g = exact(name);
    const pts = [];
    for (let e = 1; e <= 16; e++) {
      const d = Math.abs(fd(name, 10 ** -e) - g);
      pts.push([e, Math.max(-13, Math.log10(Math.max(d, 1e-17)))]);   // error 0 is drawn at the bottom
    }
    plot.clear().axes();
    plot.line(pts, { color: C.base, width: 2.5 });
    for (const p of pts) plot.point(p[0], p[1], { color: C.base, r: 3 });
    const e0 = Math.round(lh.get()), cur = pts[e0 - 1];
    plot.point(cur[0], cur[1], { color: C.black, r: 6 });
    const best = pts.reduce((a, b) => (b[1] < a[1] ? b : a));
    plot.point(best[0], best[1], { color: C.green, shape: 'ring', r: 9 });
    plot.text(3, -11.5, 'truncation error', { color: C.gray }).text(16, -1, 'rounding error', { color: C.gray, align: 'right' });
    const h = 10 ** -e0, est = fd(name, h), ae = Math.abs(est - g);
    plot.tag(cur[0], cur[1] + 0.5, `error ${ae === 0 ? '0' : ae.toExponential(1)}`, { align: cur[0] > 12 ? 'right' : 'left', baseline: 'bottom', border: C.black });
    plot.tag(16.5, 1.5, `best h ≈ 1e-${best[0]}`, { align: 'right', baseline: 'top', color: C.darkgreen });
    if (g === 0) plot.tag(1, 1.5, 'x₂ = 0: ε does not depend on this weight', { baseline: 'top', color: C.gray });
    const N = 6;
    cost.update([{ label: 'forward diff.', value: N + 1, sub: 'N + 1', color: central.get() ? C.lightgray : C.orange },
      { label: 'central diff.', value: 2 * N, sub: '2N', color: central.get() ? C.orange : C.lightgray },
      { label: 'backprop', value: 3, sub: '≈ 3 passes', color: C.base, highlight: true }]);
    ui.readout.textContent = `∂ε/∂w = ${g.toFixed(7)} (backprop),  ${est.toPrecision(10)} (h = 1e-${e0})`;
  }
  draw();
}
