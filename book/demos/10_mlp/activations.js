// Activation functions and their derivatives (slides "Multi-Layer Perceptrons (cont.)", "Activations and Derivatives").
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, legend, fmt, sigmoid } = PR;
  const ui = layout(el, {
    title: 'Activation f(net) and its slope f′(net)',
    caption: 'Left: the activation functions, right: their derivatives. Every sensitivity δ in backpropagation contains the ' +
      'factor f′(net); the readout also shows (f′)¹⁰, the best case for a chain of ten layers with weights 1.',
  });
  const pf = new Plot(ui.stage, { width: 330, height: 260, xlim: [-5, 5], ylim: [-1.2, 2.2], xlabel: 'net', ylabel: 'f(net)' });
  const pd = new Plot(ui.stage, { width: 330, height: 260, xlim: [-5, 5], ylim: [-0.1, 1.2], xlabel: 'net', ylabel: 'f′(net)' });
  legend(ui.stage, [[C.base, 'sigmoid', '-'], [C.orange, 'tanh', '-'], [C.green, 'ReLU', '-'], [C.gray, 'step / linear', '-']]);
  const net = slider(ui.controls, 'net', { min: -5, max: 5, step: 0.05, value: 0 }, draw);
  const extra = checkbox(ui.controls, 'show step and linear', false, draw);
  const A = [
    { name: 'sigmoid', color: C.base, f: sigmoid, d: (z) => sigmoid(z) * (1 - sigmoid(z)) },
    { name: 'tanh', color: C.orange, f: Math.tanh, d: (z) => 1 - Math.tanh(z) ** 2 },
    { name: 'ReLU', color: C.green, f: (z) => Math.max(0, z), d: (z) => (z > 0 ? 1 : 0) },
  ];
  const E = [
    { name: 'step', color: C.gray, f: (z) => (z > 0 ? 1 : 0), d: () => 0 },
    { name: 'linear', color: C.gray, f: (z) => z, d: () => 1, dash: [5, 4] },
  ];
  function draw() {
    const z = net.get(), list = extra.get() ? [...A, ...E] : A;
    pf.clear().axes({ origin: true });
    pd.clear().axes({ origin: true });
    for (const a of list) {
      // draw ReLU / step derivatives piecewise so no vertical line appears at 0
      pf.fn(a.f, { color: a.color, width: 2.5, dash: a.dash || null, domain: a.name === 'step' ? [0.0001, 5] : undefined });
      if (a.name === 'step') pf.line([[-5, 0], [0, 0]], { color: a.color, width: 2.5 });
      if (a.name === 'ReLU' || a.name === 'step') {
        pd.line([[-5, a.d(-1)], [0, a.d(-1)]], { color: a.color, width: 2.5 });
        pd.line([[0, a.d(1)], [5, a.d(1)]], { color: a.color, width: 2.5 });
      } else pd.fn(a.d, { color: a.color, width: 2.5, dash: a.dash || null });
      pf.point(z, a.f(z), { color: a.color, r: 4 });
      pd.point(z, a.d(z), { color: a.color, r: 4 });
    }
    pd.line([[z, -0.1], [z, 1.2]], { color: C.black, width: 1, dash: [3, 3] });
    pf.line([[z, -1.2], [z, 2.2]], { color: C.black, width: 1, dash: [3, 3] });
    ui.readout.textContent = `net = ${fmt(z)}:  ` + list.map((a) => `${a.name}: f = ${fmt(a.f(z))}, f′ = ${fmt(a.d(z))}, (f′)¹⁰ = ${fmt(a.d(z) ** 10, 2)}`).join(';  ');
  }
  draw();
}
