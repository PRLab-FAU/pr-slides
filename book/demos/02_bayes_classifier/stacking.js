// Bayes rule as stacking (slide "Bayes Rule as Stacking"): p(y=1) p(x|y=1) and p(y=2) p(x|y=2) stacked give the
// evidence p(x); each class's share of the column is its posterior p(y|x).
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Evidence = height of the stack, posterior = share of the column',
    caption: 'Top: blue area p(y=1) p(x|y=1), orange area p(y=2) p(x|y=2) stacked on top; the black outline is the evidence ' +
      'p(x). Bottom: every column rescaled to height 1 -- the posteriors. Drag the probe (black line) or use the sliders; ' +
      'dashed: decision boundary (posterior 0.5).',
  });
  const top = new Plot(ui.stage, { width: 460, height: 230, xlim: [-4, 4.5], ylim: [0, 0.42], xlabel: 'x', ylabel: 'p(y) p(x|y)' });
  const bot = new Plot(ui.stage, { width: 460, height: 190, xlim: [-4, 4.5], ylim: [0, 1], xlabel: 'x', ylabel: 'p(y|x)' });
  const pr = slider(ui.controls, 'prior p(y=1)', { min: 0.05, max: 0.95, step: 0.01, value: 0.7 }, draw);
  const m2 = slider(ui.controls, 'mean of class 2', { min: -1, max: 4, step: 0.05, value: 1.5 }, draw);
  const s2 = slider(ui.controls, 'std. dev. of class 2', { min: 0.4, max: 2.5, step: 0.05, value: 1 }, draw);
  let x0 = 0;
  const probe = (P) => P.draggable(() => [x0, P === top ? 0.02 : 0.05], (u) => { x0 = u; draw(); });
  probe(top); probe(bot);
  const N = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (Math.sqrt(2 * Math.PI) * s);
  const xs = Array.from({ length: 171 }, (_, i) => -4 + i * 0.05);
  function draw() {
    const p1 = pr.get(), p2 = 1 - p1, mu2 = m2.get(), sd2 = s2.get();
    const g1 = (x) => p1 * N(x, -1, 1), g2 = (x) => p2 * N(x, mu2, sd2), post = (x) => g1(x) / (g1(x) + g2(x));
    // boundaries: sign changes of g1 - g2 on a fine grid, refined by bisection
    const bnd = [];
    for (let i = 0; i < 850; i++) {
      let a = -4 + i * 0.01, b = a + 0.01;
      if ((g1(a) - g2(a)) * (g1(b) - g2(b)) < 0) { for (let k = 0; k < 30; k++) { const c = (a + b) / 2; if ((g1(a) - g2(a)) * (g1(c) - g2(c)) <= 0) b = c; else a = c; } bnd.push((a + b) / 2); }
    }
    const ymax = Math.max(0.3, 1.1 * Math.max(...xs.map((x) => g1(x) + g2(x))));
    top.setLimits([-4, 4.5], [0, ymax]);
    top.clear();
    top.line([[-4, 0], ...xs.map((x) => [x, g1(x)]), [4.5, 0]], { fill: alpha(C.base, 0.4), width: 0 });
    top.line([...xs.map((x) => [x, g1(x)]), ...xs.slice().reverse().map((x) => [x, g1(x) + g2(x)])], { fill: alpha(C.orange, 0.4), width: 0 });
    top.axes();
    top.line(xs.map((x) => [x, g1(x) + g2(x)]), { color: C.black, width: 2.5 });
    bot.clear();
    bot.line([[-4, 0], ...xs.map((x) => [x, post(x)]), [4.5, 0]], { fill: alpha(C.base, 0.4), width: 0 });
    bot.line([...xs.map((x) => [x, post(x)]), [4.5, 1], [-4, 1]], { fill: alpha(C.orange, 0.4), width: 0 });
    bot.axes({ yticks: [0, 0.5, 1] });
    bot.line(xs.map((x) => [x, post(x)]), { color: C.base, width: 2 });
    for (const b of bnd) { top.line([[b, 0], [b, ymax]], { color: C.black, width: 1.5, dash: [5, 4] }); bot.line([[b, 0], [b, 1]], { color: C.black, width: 1.5, dash: [5, 4] }); }
    const a = g1(x0), b = g2(x0), ev = a + b;
    top.line([[x0, 0], [x0, a]], { color: C.blue, width: 4 });
    top.line([[x0, a], [x0, ev]], { color: C.orange, width: 4 });
    bot.line([[x0, 0], [x0, a / ev]], { color: C.blue, width: 4 });
    bot.line([[x0, a / ev], [x0, 1]], { color: C.orange, width: 4 });
    const right = x0 < 1.5, al = right ? 'left' : 'right', dx = right ? 0.12 : -0.12;
    top.tag(x0 + dx, ev, `p(x) = ${fmt(a, 3)} + ${fmt(b, 3)} = ${fmt(ev, 3)}`, { align: al, baseline: 'bottom', size: 11 });
    bot.tag(x0 + dx, Math.min(0.88, Math.max(0.12, a / ev)), `p(y=1|x) = ${fmt(a, 3)}/${fmt(ev, 3)} = ${fmt(a / ev, 3)}`, { align: al, size: 11, color: C.blue });
    bnd.forEach((v, i) => bot.tag(v, 0.98 - 0.13 * i, `boundary ${fmt(v, 3)}`, { align: v > 3 ? 'right' : 'left', baseline: 'top', size: 10 }));
    ui.readout.textContent = '';
  }
  draw();
}
