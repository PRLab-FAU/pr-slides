// Base rates (Geek Break "Base rates (1/3)-(3/3)"): a test with sensitivity p(pos|ill) and false-alarm rate
// p(pos|healthy); the posterior p(ill|pos) depends strongly on the prior p(ill).
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Count people, not percentages: p(ill | positive test)',
    caption: 'Left: 1000 patients, blue = ill, orange = healthy; filled = positive test, faint = negative test. ' +
      'Right: p(ill|pos) as a function of the prior p(ill) for the current test (log axis); dashed: the sensitivity.',
  });
  const grid = new Plot(ui.stage, { width: 340, height: 230, xlim: [-0.5, 39.5], ylim: [-0.5, 24.5], margin: 8 });
  const curve = new Plot(ui.stage, { width: 340, height: 230, xlim: [-3, 0], ylim: [0, 1.05], xlabel: 'log₁₀ p(ill)', ylabel: 'p(ill|pos)' });
  const lp = slider(ui.controls, 'prior p(ill)', { min: -3, max: 0, step: 0.01, value: -2, format: (v) => fmt(10 ** v, 3) }, draw);
  const sens = slider(ui.controls, 'sensitivity p(pos|ill)', { min: 0.5, max: 1, step: 0.01, value: 0.8 }, draw);
  const fa = slider(ui.controls, 'false-alarm rate p(pos|healthy)', { min: 0, max: 0.3, step: 0.0005, value: 50 / 990, format: (v) => fmt(v, 3) }, draw);
  button(ui.controls, 'Screening (1 %)', () => { lp.set(-2); draw(); });
  button(ui.controls, 'Specialist clinic (50 %)', () => { lp.set(Math.log10(0.5)); draw(); });
  const post = (pi, se, f) => se * pi / (se * pi + f * (1 - pi));
  function draw() {
    const pi = 10 ** lp.get(), se = sens.get(), f = fa.get();
    const nIll = Math.round(1000 * pi), tp = Math.round(nIll * se), fp = Math.round((1000 - nIll) * f);
    grid.clear();
    for (let i = 0; i < 1000; i++) {
      const ill = i < nIll, pos = ill ? i < tp : i - nIll < fp;
      const col = ill ? C.base : C.orange;
      grid.point(i % 40, 24 - Math.floor(i / 40), { color: pos ? col : alpha(col, 0.22), shape: ill ? 'o' : 's', r: 3 });
    }
    curve.clear().axes({ xticks: [-3, -2, -1, 0], yticks: [0, 0.5, 1] });
    curve.line([[-3, se], [0, se]], { color: C.gray, width: 1.5, dash: [5, 4] });
    curve.fn((l) => post(10 ** l, se, f), { color: C.base, width: 2.5 });
    curve.point(lp.get(), post(pi, se, f), { color: C.orange, r: 6 });
    const pp = post(pi, se, f);
    const lo = lp.get() <= -1;   // below right of the point while the curve is low, above left when it is high
    curve.tag(lp.get() + (lo ? 0.1 : -0.1), pp + (lo ? -0.04 : 0.04), `p(ill|pos) = ${fmt(pp, 3)}`, { align: lo ? 'left' : 'right', baseline: lo ? 'top' : 'bottom', size: 11, color: C.orange });
    curve.tag(-3, se, 'sensitivity', { baseline: 'bottom', size: 10, color: C.gray });
    ui.readout.textContent = `of ${tp + fp} positive tests ${tp} are ill (${nIll} ill, ${1000 - nIll} healthy)`;
  }
  draw();
}
