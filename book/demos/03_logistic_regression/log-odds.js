// Why "regression"? (Geek Breaks "Odds and log-odds", "Regress first, threshold later"): a line F(x) = w₀ + w₁x is the
// regressed log-odds of class 0, the sigmoid turns it into p(y=0|x) = g(F(x)); the decision is g ≷ 1/2, i.e. F ≷ 0.
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha, sigmoid } = PR;
  const ui = layout(el, {
    title: 'Regress first, threshold later: F(x) = w₀ + w₁·x and p(y=0|x) = g(F(x))',
    caption: 'Top: the regression function F(x), the log-odds of class 0. Bottom: the posterior p(y=0|x) = g(F(x)); shaded ' +
      'blue where class 0 is decided (F > 0), orange where class 1 is decided. Drag the black point in the lower plot.',
  });
  const opts = { width: 440, height: 190, xlim: [-2, 5], xlabel: 'x' };
  const top = new Plot(ui.stage, { ...opts, ylim: [-3.6, 3.6], ylabel: 'F(x)' });
  const bot = new Plot(ui.stage, { ...opts, ylim: [-0.05, 1.08], ylabel: 'g(F(x))' });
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
    const f = F(xq), p = sigmoid(f);
    top.point(xq, f, { color: C.black, r: 4 });
    bot.point(xq, p, { color: C.black, r: 6 });
    ui.readout.textContent = `threshold F(x) = 0 at x = ${thr === null ? '— (F is constant)' : fmt(thr)};  at x = ${fmt(xq)}: ` +
      `log-odds F = ${fmt(f)}, odds e^F = ${fmt(Math.exp(f))} : 1, p(y=0|x) = ${fmt(p)}  ⇒  decide class ${f > 0 ? 0 : 1}`;
  }
  draw();
}
