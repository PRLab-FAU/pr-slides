// Loss functions of the margin and what AdaBoost estimates (slides "Exponential Loss (cont.)" -- loss comparison and
// discussion, Geek Break "What AdaBoost estimates (1/3)-(3/3)"): 0-1, squared (1 − z)², exponential e^(−z), hinge and
// logistic log(1 + e^(−2z)); the weight of a sample in the next round is the slope −dL/dz. The expected exponential
// loss p e^(−f) + (1 − p) e^f is minimal at half the log-odds f* = ½ log(p/(1 − p)).
export function mount(el, PR) {
  const { C, Plot, layout, slider, legend, fmt, bars } = PR;
  const ui = layout(el, {
    title: 'Losses of the margin z = y f(x), and the minimizer of the exponential loss',
    caption: 'Left: losses over the margin; vertical line: the margin of one sample. Right: expected exponential loss ' +
      'J(f) = p e^(−f) + (1 − p) e^f at one input with posterior p = p(y = 1 | x); the dot marks f* = ½ log(p/(1 − p)). ' +
      'Bottom: the losses at the chosen margin, and the weight of the sample in the next round (the slope −dL/dz).',
  });
  const wrap = ui.stage;
  const L = new Plot(wrap, { width: 360, height: 280, xlim: [-3, 3], ylim: [-0.2, 4], xlabel: 'margin z = y f(x)', ylabel: 'loss' });
  const R = new Plot(wrap, { width: 300, height: 280, xlim: [-2.5, 2.5], ylim: [0, 4], xlabel: 'score f', ylabel: 'J(f)' });
  const lg = legend(wrap, [[C.gray, '(0,1)', '-'], [C.green, 'squared (1−z)²', '-'], [C.blue, 'exponential e^(−z)', '-'], [C.orange, 'hinge max(0, 1−z)', '-'], [C.red, 'logistic log(1+e^(−2z))', '-']]);
  lg.style.flexBasis = '100%';
  const bl = bars(wrap, { width: 380, height: 170, ylabel: 'loss at z' });
  const bw = bars(wrap, { width: 280, height: 170, ylabel: 'weight −dL/dz' });
  const zs = slider(ui.controls, 'margin z', { min: -3, max: 3, step: 0.05, value: -1 }, draw);
  const ps = slider(ui.controls, 'posterior p', { min: 0.02, max: 0.98, step: 0.01, value: 0.75 }, draw);
  function draw() {
    const z = zs.get(), p = ps.get();
    L.clear().axes({ origin: true });
    L.line([[-2.5, 1], [0, 1], [0, 0], [3, 0]], { color: C.gray, width: 2 });
    L.fn((t) => (1 - t) ** 2, { color: C.green, width: 2 });
    L.fn((t) => Math.max(0, 1 - t), { color: C.orange, width: 2 });
    L.fn((t) => Math.log(1 + Math.exp(-2 * t)), { color: C.red, width: 2 });
    L.fn((t) => Math.exp(-t), { color: C.blue, width: 3 });
    L.line([[z, -0.2], [z, 4]], { color: C.black, width: 1, dash: [3, 3] });
    const fs = 0.5 * Math.log(p / (1 - p)), J = (f) => p * Math.exp(-f) + (1 - p) * Math.exp(f);
    R.clear().axes({ origin: true });
    R.fn(J, { color: C.blue, width: 2.5 });
    R.point(fs, J(fs), { color: C.red, r: 5 });
    R.tag(0, 3.95, `f* = ${fmt(fs)};  1/(1 + e^(−2f*)) = ${fmt(1 / (1 + Math.exp(-2 * fs)))}`, { align: 'center', baseline: 'top', size: 10, color: C.red });
    const losses = [['0-1', z <= 0 ? 1 : 0, C.gray], ['squared', (1 - z) ** 2, C.green], ['exp', Math.exp(-z), C.blue], ['hinge', Math.max(0, 1 - z), C.orange], ['logistic', Math.log(1 + Math.exp(-2 * z)), C.red]];
    losses.forEach(([, v, col]) => { if (v < 4) L.point(z, v, { color: col, r: 3.5 }); });
    bl.update(losses.map(([label, value, color]) => ({ label, value, color })));
    bw.update([{ label: 'exponential', sub: 'e^(−z)', value: Math.exp(-z), color: C.blue }, { label: 'logistic', sub: '2/(1 + e^(2z))', value: 2 / (1 + Math.exp(2 * z)), color: C.red }]);
    ui.readout.textContent = '';
  }
  draw();
}
