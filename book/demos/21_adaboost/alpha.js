// Classifier weight and the error bound (slides "AdaBoost (cont.)" -- α_t over err_t, "Exponential Loss (cont.)" --
// J(β) = (1 − err) e^(−β) + err e^β with minimum at β = ½ log((1 − err)/err), Geek Break "Error bound (2/3)-(3/3)":
// min J = Z = 2√(err(1 − err)) = √(1 − 4γ²) ≤ e^(−2γ²), zero training errors after T > ln m / (2γ²) rounds.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt } = PR;
  const ui = layout(el, {
    title: 'How much does a weak classifier with weighted error err count?',
    caption: 'Left: α = log((1 − err)/err) (blue) and the weight factor e^α for misclassified samples (orange); gray: err > ½ ' +
      'would invert the vote. Right: J(β) for the current err (black); the dot is its minimum β = α/2 with value Z.',
  });
  const L = new Plot(ui.stage, { width: 330, height: 280, xlim: [0, 1], ylim: [-4, 6], xlabel: 'err_t', ylabel: '' });
  const R = new Plot(ui.stage, { width: 330, height: 280, xlim: [-0.5, 2.5], ylim: [0, 1.6], xlabel: 'β', ylabel: 'J(β)' });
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
    if (b > -0.5 && b < 2.5) R.point(b, Z, { color: C.red, r: 5, label: 'Z' });
    let txt = `err = ${fmt(e)}:  α = ${fmt(a, 3)},  e^α = ${fmt(Math.exp(a), 3)},  β = α/2 = ${fmt(b, 3)},  Z = 2√(err(1−err)) = ${fmt(Z, 3)}`;
    if (g > 0) {
      const T = Math.floor(Math.log(m) / (2 * g * g)) + 1;
      txt += `;  edge γ = ${fmt(g, 3)}: bound after T rounds ≤ e^(−2Tγ²), zero training errors guaranteed after T = ${T} rounds (m = ${m})`;
    } else txt += '  --  not better than guessing: α ≤ 0, the vote would be ignored or inverted';
    ui.readout.textContent = txt;
  }
  draw();
}
