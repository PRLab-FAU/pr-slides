// Why "regression"? (Geek Breaks "Odds and log-odds", "Regress first, threshold later"): a line F(x) = w₀ + w₁x is the
// regressed log-odds of class 0, the sigmoid turns it into p(y=0|x) = g(F(x)); the decision is g ≷ 1/2, i.e. F ≷ 0.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha, sigmoid, bars, column } = PR;
  const ui = layout(el, {
    title: 'Regress first, threshold later: F(x) = w₀ + w₁·x and p(y=0|x) = g(F(x))',
    caption: 'Top: the regression function F(x), the log-odds of class 0. Bottom: the posterior p(y=0|x) = g(F(x)); shaded ' +
      'blue where class 0 is decided (F > 0), orange where class 1 is decided. Drag the black point in the lower plot. Right: ' +
      'the two posteriors at the point; the odds e^F are their ratio.',
  });
  const opts = { width: 440, height: 190, xlim: [-2, 5], xlabel: 'x' };
  const left = column(ui.stage);
  const top = new Plot(left, { ...opts, ylim: [-3.6, 3.6], ylabel: 'F(x)' });
  const bot = new Plot(left, { ...opts, ylim: [-0.05, 1.08], ylabel: 'g(F(x))' });
  const post = bars(column(ui.stage), { width: 260, height: 220, ylabel: 'posterior at x', ymax: 1.35 });
  const w0 = slider(ui.controls, 'offset w₀', { min: -4, max: 4, step: 0.1, value: 1.5 }, draw);
  const w1 = slider(ui.controls, 'slope w₁', { min: -3, max: 3, step: 0.1, value: -1 }, draw);
  let xq = 0;
  bot.draggable(() => [xq, sigmoid(w0.get() + w1.get() * xq)], (x) => { xq = x; draw(); });
  function draw() {
    const F = (x) => w0.get() + w1.get() * x, region = (x) => alpha(F(x) > 0 ? C.base : C.orange, 0.13);
    const thr = Math.abs(w1.get()) > 1e-9 ? -w0.get() / w1.get() : null;
    top.clear().field((x) => region(x), 6).axes({ origin: true });
    top.fn(F, { color: C.orange, width: 3 });
    bot.clear().field((x) => region(x), 6).axes();
    bot.hyperplane([0, 1], -0.5, { color: C.gray, width: 1, dash: [4, 4] });
    bot.fn((x) => sigmoid(F(x)), { color: C.base, width: 3 });
    if (thr !== null && thr > -2 && thr < 5) for (const P of [top, bot]) P.hyperplane([1, 0], -thr, { color: C.black, width: 1.5, dash: [2, 3] });
    const f = F(xq), p = sigmoid(f), right = xq > 2.2;
    top.point(xq, f, { color: C.black, r: 4 });
    bot.point(xq, p, { color: C.black, r: 6 });
    const tx = right ? xq - 0.25 : xq + 0.25, al = right ? 'right' : 'left';
    top.tag(tx, Math.max(-3.2, Math.min(3.2, f)), `F = ${fmt(f)}`, { align: al });
    bot.tag(tx, Math.max(0.08, Math.min(0.92, p)), `p = ${fmt(p)}`, { align: al });
    if (thr !== null && thr > -2 && thr < 5) top.tag(thr, 3.5, `x = ${fmt(thr)}`, { align: thr > 3.5 ? 'right' : 'left', baseline: 'top' });
    const odds = Math.exp(f);
    post.update([
      { label: 'p(y=0|x)', value: p, color: C.base, highlight: f > 0 },
      { label: 'p(y=1|x)', value: 1 - p, color: C.orange, highlight: f <= 0 },
    ]);
    post.plot.tag(1, 1.33, `odds ${odds >= 1 ? fmt(odds) + ' : 1' : '1 : ' + fmt(1 / odds)}`, { align: 'center', baseline: 'top' });
    ui.readout.textContent = `decide class ${f > 0 ? 0 : 1}` + (thr === null ? '  (F is constant: no threshold)' : '');
  }
  draw();
}
