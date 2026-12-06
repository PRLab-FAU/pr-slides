// Operator norm of a matrix (slide "Norms (cont.)": ‖X‖₂ = sup{‖Xu‖₂ : ‖u‖₂ ≤ 1} = σ_max(X) = √λ_max(XᵀX)),
// compared with the Frobenius norm (slide "Inner Product (cont.)").
export function mount(el, PR) {
  const { C, Plot, layout, slider, la, fmt, alpha, linspace, column, trace, bars } = PR;
  const ui = layout(el, {
    title: 'Operator norm: how far can X stretch a unit vector?',
    caption: 'Left: the unit circle and a unit vector u (drag it). Right: the image ellipse {Xu : ‖u‖₂ = 1} and Xu. Its longest ' +
      'semi-axis (blue) is σ_max = ‖X‖₂. Set the entries of the 2×2 matrix X with the sliders. Right, top: the stretch ‖Xu‖₂ for ' +
      'every direction φ of u (dashed line: current u); its maximum is σ_max, its minimum σ_min. Right, bottom: ‖X‖₂ vs. the Frobenius norm.',
  });
  const opt = { width: 245, height: 245, equal: true };
  const L = new Plot(ui.stage, { ...opt, xlim: [-1.5, 1.5], ylim: [-1.5, 1.5], xlabel: 'u₁', ylabel: 'u₂' });
  const R = new Plot(ui.stage, { ...opt, xlim: [-4, 4], ylim: [-4, 4], xlabel: '(Xu)₁', ylabel: '(Xu)₂' });
  const e = [['x₁₁', 2], ['x₁₂', 1], ['x₂₁', 0.5], ['x₂₂', 1]].map(([n, v]) => slider(ui.controls, n, { min: -3, max: 3, step: 0.1, value: v }, draw));
  const col = column(ui.stage);
  const ts = trace(col, { width: 280, height: 150, xlabel: 'direction φ of u (°)', ylabel: '‖Xu‖₂' });
  const bn = bars(col, { width: 280, height: 140, ylabel: 'norm' });
  const phis = linspace(0, 360, 181);
  let phi = 0.3;
  L.draggable(() => [Math.cos(phi), Math.sin(phi)], (a, b) => { phi = Math.atan2(b, a); draw(); });
  function draw() {
    const X = [[e[0].get(), e[1].get()], [e[2].get(), e[3].get()]];
    const { values, vectors } = la.eigSym(la.matmul(la.T(X), X));
    const smax = Math.sqrt(Math.max(values[0], 0)), smin = Math.sqrt(Math.max(values[1], 0));
    const u = [Math.cos(phi), Math.sin(phi)], Xu = la.matvec(X, u);
    L.clear(); L.axes({ origin: true, grid: false });
    L.ellipse([0, 0], [[1, 0], [0, 1]], 1, { color: C.base, width: 2 });
    L.arrow([0, 0], vectors[0], { color: alpha(C.blue, .4), width: 1.5, label: 'v₁' });
    L.arrow([0, 0], u, { color: C.red, label: 'u' });
    R.clear(); R.axes({ origin: true, grid: false });
    R.line(linspace(0, 2 * Math.PI, 120).map((t) => la.matvec(X, [Math.cos(t), Math.sin(t)])), { color: C.base, width: 2 });
    R.arrow([0, 0], la.matvec(X, vectors[0]), { color: C.blue, label: 'σ_max' });
    R.arrow([0, 0], Xu, { color: C.red, label: 'Xu' });
    const fro = Math.sqrt(X.flat().reduce((s, v) => s + v * v, 0)), nXu = Math.hypot(...Xu);
    // stretch over all directions, current direction marked
    const deg = ((phi * 180 / Math.PI) % 360 + 360) % 360, top = Math.max(smax, 0.5) * 1.35;
    ts.update([{ points: phis.map((t) => [t, Math.hypot(...la.matvec(X, [Math.cos(t * Math.PI / 180), Math.sin(t * Math.PI / 180)]))]), color: C.base }],
      { mark: deg, xlim: [0, 360], ylim: [0, top] });
    ts.plot.line([[0, smax], [360, smax]], { color: C.blue, width: 1, dash: [4, 3] });
    ts.plot.line([[0, smin], [360, smin]], { color: C.gray, width: 1, dash: [4, 3] });
    ts.plot.point(deg, nXu, { color: C.red, r: 5 });
    ts.plot.tag(355, top * 0.97, `‖Xu‖₂ = ${fmt(nXu, 3)}`, { size: 11, align: 'right', baseline: 'top', color: C.red });
    bn.update([
      { label: '‖Xu‖₂', value: nXu, color: C.red },
      { label: 'σ_max', value: smax, color: C.blue, sub: '= ‖X‖₂' },
      { label: 'σ_min', value: smin, color: C.gray },
      { label: '‖X‖_F', value: fro, color: C.green },
    ]);
    ui.readout.textContent = `‖X‖_F = √(σ_max² + σ_min²) ≥ ‖X‖₂`;
  }
  draw();
}
