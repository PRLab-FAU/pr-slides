// Softmax (Geek Breaks "Softmax (1/2) Bayes' rule for K classes" and "(2/2) Two classes and the sharp limit"):
// p(y=k|x) = e^{a F_k} / Σ_j e^{a F_j}; scores (2, 1, 0) give (0.67, 0.24, 0.09); a → 0 uniform, a → ∞ one-hot.
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, button, fmt } = PR;
  const ui = layout(el, {
    title: 'Softmax: scores in, probabilities out',
    caption: 'Left: the class probabilities p(y=k|x) as bars, with the score F_k written above each bar. Right: the three ' +
      'probabilities as functions of the scale a for the current scores; the vertical line marks the current a.',
  });
  const L = new Plot(ui.stage, { width: 300, height: 280, xlim: [0.4, 3.6], ylim: [0, 1.1], xlabel: 'class k', ylabel: 'p(y=k|x)' });
  const R = new Plot(ui.stage, { width: 340, height: 280, xlim: [0, 5], ylim: [0, 1.05], xlabel: 'scale a', ylabel: 'p(y=k|x)' });
  const F = [2, 1, 0].map((v, k) => slider(ui.controls, `score F${k + 1}`, { min: -3, max: 3, step: 0.1, value: v }, draw));
  const a = slider(ui.controls, 'scale a', { min: 0, max: 5, step: 0.05, value: 1 }, draw);
  button(ui.controls, 'add +1 to all scores', () => { F.forEach((s) => s.set(Math.min(3, s.get() + 1))); draw(); });
  button(ui.controls, 'slide example (2, 1, 0)', () => { F.forEach((s, k) => s.set(2 - k)); a.set(1); draw(); });
  const softmax = (sc, s) => {
    const mx = Math.max(...sc.map((f) => s * f)), e = sc.map((f) => Math.exp(s * f - mx)), sum = e.reduce((u, v) => u + v, 0);
    return e.map((v) => v / sum);
  };
  function draw() {
    const sc = F.map((s) => s.get()), s = a.get(), p = softmax(sc, s);
    L.clear().axes({ xticks: [1, 2, 3], yticks: [0, 0.5, 1] });
    p.forEach((pk, k) => {
      L.line([[k + 0.7, 0], [k + 1.3, 0], [k + 1.3, pk], [k + 0.7, pk]], { color: CLASS[k], width: 1, fill: CLASS[k] });
      L.text(k + 1, pk + 0.05, `F=${fmt(sc[k], 2)}: ${pk.toFixed(2)}`, { align: 'center', size: 11 });
    });
    R.clear().axes();
    R.hyperplane([0, 1], -1 / 3, { color: C.lightgray, width: 1, dash: [4, 4] });
    for (let k = 0; k < 3; k++) R.fn((t) => softmax(sc, t)[k], { color: CLASS[k], width: 2.5, domain: [0, 5] }, 120);
    R.hyperplane([1, 0], -s, { color: C.black, width: 1, dash: [3, 3] });
    const e = sc.map((f) => Math.exp(s * f)), sum = e.reduce((u, v) => u + v, 0);
    ui.readout.textContent = `e^(aF) = (${e.map((v) => fmt(v)).join(', ')}), sum = ${fmt(sum)}  ⇒  p = (${p.map((v) => v.toFixed(3)).join(', ')}),  ` +
      `Σp = ${fmt(p.reduce((u, v) => u + v, 0))}.  Two-class check: e^(aF₁)/(e^(aF₁)+e^(aF₂)) = g(a(F₁−F₂)) = ${fmt(1 / (1 + Math.exp(-s * (sc[0] - sc[1]))))}`;
  }
  draw();
}
