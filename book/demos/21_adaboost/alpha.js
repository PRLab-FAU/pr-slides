// Classifier weight and the error bound (slides "AdaBoost (cont.)" -- α_t over err_t, "Exponential Loss (cont.)" --
// J(β) = (1 − err) e^(−β) + err e^β with minimum at β = ½ log((1 − err)/err), Geek Break "Error bound (2/3)-(3/3)":
// min J = Z = 2√(err(1 − err)) = √(1 − 4γ²) ≤ e^(−2γ²), zero training errors after T > ln m / (2γ²) rounds.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, trace } = PR;
  const ui = layout(el, {
    title: 'How much does a weak classifier with weighted error err count?',
    caption: 'Left: α = log((1 − err)/err) (blue) and the weight factor e^α for misclassified samples (orange); gray: err > ½ ' +
      'would invert the vote. Right: J(β) for the current err (black); the dot is its minimum β = α/2 with value Z. ' +
      'Bottom: the bound e^(−2Tγ²) on the training error after T rounds with this edge γ = ½ − err (log scale); once it ' +
      'falls below 1/m (dashed) no training error is left.',
  });
  const L = new Plot(ui.stage, { width: 330, height: 280, xlim: [0, 1], ylim: [-4, 6], xlabel: 'err_t', ylabel: '' });
  const R = new Plot(ui.stage, { width: 330, height: 280, xlim: [-0.5, 2.5], ylim: [0, 1.6], xlabel: 'β', ylabel: 'J(β)' });
  const bt = trace(ui.stage, { width: 460, height: 180, xlabel: 'rounds T', ylabel: 'bound e^(−2Tγ²)', log: true });
  const es = slider(ui.controls, 'weighted error err_t', { min: 0.02, max: 0.7, step: 0.01, value: 0.2 }, draw);
  const ms = slider(ui.controls, 'training samples m', { min: 10, max: 10000, step: 10, value: 10, format: (v) => v.toFixed(0) }, draw);
  function draw() {
    const e = es.get(), m = ms.get(), a = Math.log((1 - e) / e), b = a / 2, Z = 2 * Math.sqrt(e * (1 - e)), g = 0.5 - e;
    L.clear();
    L.field((x) => (x > 0.5 ? 'rgba(138,138,138,0.15)' : null), 6);
    L.axes({ origin: true });
    L.fn((x) => Math.log((1 - x) / x), { color: C.base, width: 2.5, domain: [0.005, 0.995] });
    L.fn((x) => (1 - x) / x, { color: C.orange, width: 2, domain: [0.13, 0.995] });
    L.point(e, a, { color: C.base, r: 5 }); L.point(e, Math.min(6, (1 - e) / e), { color: C.orange, shape: 's', r: 4 });
    R.clear().axes({ origin: true });
    R.fn((t) => (1 - e) * Math.exp(-t) + e * Math.exp(t), { color: C.black, width: 2.5 });
    R.line([[-0.5, 1], [2.5, 1]], { color: C.gray, width: 1, dash: [4, 4] });
    if (b > -0.5 && b < 2.5) {
      R.point(b, Z, { color: C.red, r: 5 });
      R.tag(Math.min(b, 1.2), Z - 0.06, `β = α/2 = ${fmt(b, 3)},  Z = ${fmt(Z, 3)}`, { baseline: 'top', size: 10, color: C.red });
    }
    const rt = e > 0.45;
    L.tag(e + (rt ? -0.03 : 0.03), Math.max(-3.6, Math.min(5.4, a)), `α = ${fmt(a, 3)}`, { align: rt ? 'right' : 'left', baseline: 'top', size: 10, color: C.base });
    if ((1 - e) / e < 6) L.tag(e + (rt ? -0.03 : 0.03), (1 - e) / e, `e^α = ${fmt(Math.exp(a), 3)}`, { align: rt ? 'right' : 'left', baseline: 'bottom', size: 10, color: C.orange });
    // the error bound over the rounds and the number of rounds to zero training errors
    if (g > 0) {
      const T = Math.floor(Math.log(m) / (2 * g * g)) + 1, Tmax = Math.max(10, Math.ceil(1.4 * T));
      const pts = Array.from({ length: 101 }, (_, i) => { const t = Tmax * i / 100; return [t, Math.exp(-2 * t * g * g)]; });
      bt.update([{ points: pts, color: C.orange }, { points: [[0, 1 / m], [Tmax, 1 / m]], color: C.gray, dash: [4, 3] }], { mark: T, xlim: [0, Tmax] });
      bt.plot.tag(T, Math.log10(1 / m), `T = ${T} rounds (m = ${m})`, { baseline: 'bottom', size: 10, color: C.black });
      ui.readout.textContent = `edge γ = ${fmt(g, 3)}: zero training errors guaranteed after T = ${T} rounds`;
    } else {
      bt.update([], { xlim: [0, 10], ylim: [-1, 0.1] });
      bt.plot.tag(5, -0.45, 'γ ≤ 0: the bound does not fall, no guarantee', { align: 'center', color: C.red });
      ui.readout.textContent = 'not better than guessing: α ≤ 0, the vote would be ignored or inverted';
    }
  }
  draw();
}
