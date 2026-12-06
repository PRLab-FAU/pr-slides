// The (0,1)-loss in practice (slide "The (0,1)-Loss in Practice"): the training error of a 1-D classifier
// f(x) = s (t - x) as a function of the boundary t is a staircase without gradient; the logistic and the hinge loss
// are convex upper bounds with a useful gradient.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, legend, rng, fmt, column, bars } = PR;
  const ui = layout(el, {
    title: 'Why we cannot train with the (0,1)-loss',
    caption: 'Top: 1-D training data, y = +1 (blue dots) and y = −1 (orange squares), and the boundary t of the classifier ' +
      'f(x) = s·(t − x) (positive left of t). Bottom: mean training loss as a function of t for the three losses of the margin ' +
      'm = y·f(x). The gradient step uses the logistic loss. Right: the three losses and their slopes (amount) at the current t.',
  });
  const left = column(ui.stage), right = column(ui.stage);
  const top = new Plot(left, { width: 440, height: 120, xlim: [-4, 4.5], ylim: [-1, 1], xlabel: 'x' });
  const bot = new Plot(left, { width: 440, height: 240, xlim: [-4, 4.5], ylim: [0, 2.5], xlabel: 't', ylabel: 'mean loss' });
  const lb = bars(right, { width: 280, height: 175, ylabel: 'loss at t' });
  const sb = bars(right, { width: 280, height: 175, ylabel: '|slope| at t: the gradient' });
  legend(left, [[C.base, '(0,1)-loss = training error', '-'], [C.orange, 'logistic log₂(1 + e^(−m))', '-'], [C.gray, 'hinge max(0, 1 − m)', '-']]);
  const ts = slider(ui.controls, 'boundary t', { min: -4, max: 4.5, step: 0.01, value: -2.5 }, draw);
  const ss = slider(ui.controls, 'scale s', { min: 0.5, max: 5, step: 0.1, value: 2 }, draw);
  button(ui.controls, 'Gradient step (logistic)', () => { ts.set(Math.max(-4, Math.min(4.5, ts.get() - 0.5 * dLog(ts.get())))); draw(); });
  const r = rng(3), X = [];
  for (let i = 0; i < 10; i++) X.push([r.normal(-1, 1), 1]);
  for (let i = 0; i < 10; i++) X.push([r.normal(1.5, 1), -1]);
  const L = {
    zo: (m) => (m > 0 ? 0 : 1),
    log: (m) => Math.log1p(Math.exp(-m)) / Math.LN2,
    hinge: (m) => Math.max(0, 1 - m),
  };
  const mean = (loss, t) => X.reduce((s, [x, y]) => s + loss(y * ss.get() * (t - x)), 0) / X.length;
  const dLog = (t) => (mean(L.log, t + 1e-4) - mean(L.log, t - 1e-4)) / 2e-4;
  function draw() {
    const t = ts.get();
    top.clear().axes({ yticks: [], grid: false });
    top.line([[t, -1], [t, 1]], { color: C.black, width: 2.5 });
    for (const [x, y] of X) top.point(x, y > 0 ? 0.3 : -0.3, { color: y > 0 ? C.base : C.orange, shape: y > 0 ? 'o' : 's', r: 4.5, ring: y * (t - x) <= 0 ? C.red : null });
    bot.clear().axes();
    bot.fn((u) => mean(L.zo, u), { color: C.base, width: 3 }, 851);
    bot.fn((u) => Math.min(2.5, mean(L.log, u)), { color: C.orange, width: 2 });
    bot.fn((u) => Math.min(2.5, mean(L.hinge, u)), { color: C.gray, width: 2, dash: [5, 4] });
    bot.line([[t, 0], [t, 2.5]], { color: C.black, width: 1, dash: [3, 3] });
    const z = mean(L.zo, t), lg = mean(L.log, t), hg = mean(L.hinge, t);
    const dz = (mean(L.zo, t + 1e-4) - mean(L.zo, t - 1e-4)) / 2e-4;
    const dh = (mean(L.hinge, t + 1e-4) - mean(L.hinge, t - 1e-4)) / 2e-4;
    const lab = ['(0,1)', 'logistic', 'hinge'], col = [C.base, C.orange, C.gray];
    lb.update([z, lg, hg].map((value, i) => ({ label: lab[i], value, color: col[i] })));
    sb.update([dz, dLog(t), dh].map((v, i) => ({ label: lab[i], value: Math.abs(v), color: col[i], sub: i === 0 ? (Math.abs(v) < 1e-9 ? 'no gradient' : 'at a jump') : '' })));
    ui.readout.textContent = `t = ${fmt(t)}: training error ${fmt(100 * z, 3)} %`;
  }
  draw();
}
