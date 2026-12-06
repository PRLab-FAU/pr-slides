// The Bayesian decision rule and its optimality (slides "The Decision Rule in Pictures", "Optimality of the Bayesian
// Classifier (cont.)"): decide for the larger p(y) p(x|y); the gray area is the Bayes error. Any other threshold t
// adds the red area to the error.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Bayes decision, Bayes error -- and any other threshold',
    caption: 'Top: blue p(y=1) p(x|y=1), orange p(y=2) p(x|y=2). Black lines: Bayes boundaries (larger curve wins), gray: ' +
      'Bayes error. Dashed: another rule "decide 1 if x < t"; red: the extra error it makes. Bottom: error of the rule ' +
      'as a function of t -- it never drops below the Bayes error (dashed).',
  });
  const top = new Plot(ui.stage, { width: 460, height: 230, xlim: [-4, 4.5], ylim: [0, 0.32], xlabel: 'x', ylabel: 'p(y) p(x|y)' });
  const bot = new Plot(ui.stage, { width: 460, height: 170, xlim: [-4, 4.5], ylim: [0, 0.4], xlabel: 't', ylabel: 'error' });
  const pr = slider(ui.controls, 'prior p(y=1)', { min: 0.05, max: 0.95, step: 0.01, value: 0.7 }, draw);
  const m2 = slider(ui.controls, 'mean of class 2', { min: -1, max: 4, step: 0.05, value: 1.5 }, draw);
  const s2 = slider(ui.controls, 'std. dev. of class 2', { min: 0.4, max: 2.5, step: 0.05, value: 1 }, draw);
  const ts = slider(ui.controls, 'other threshold t', { min: -4, max: 4.5, step: 0.01, value: 0.25 }, draw);
  button(ui.controls, 't = Bayes boundary', () => { if (last.length) ts.set(last[0]); draw(); });
  const N = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (Math.sqrt(2 * Math.PI) * s);
  const Phi = (x) => { const t = 1 / (1 + 0.2316419 * Math.abs(x)), d = 0.3989422804 * Math.exp(-x * x / 2); const p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return x > 0 ? 1 - p : p; };
  const xs = Array.from({ length: 171 }, (_, i) => -4 + i * 0.05);
  let last = [];
  function draw() {
    const p1 = pr.get(), p2 = 1 - p1, mu2 = m2.get(), sd2 = s2.get(), t = ts.get();
    const g1 = (x) => p1 * N(x, -1, 1), g2 = (x) => p2 * N(x, mu2, sd2);
    // Bayes error = integral of min(g1, g2) (wide grid), boundaries = sign changes of g1 - g2
    let bayes = 0; const h = 0.005;
    for (let x = -10; x < 12; x += h) bayes += Math.min(g1(x), g2(x)) * h;
    const bnd = [];
    for (let i = 0; i < 850; i++) {
      let a = -4 + i * 0.01, b = a + 0.01;
      if ((g1(a) - g2(a)) * (g1(b) - g2(b)) < 0) { for (let k = 0; k < 30; k++) { const c = (a + b) / 2; if ((g1(a) - g2(a)) * (g1(c) - g2(c)) <= 0) b = c; else a = c; } bnd.push((a + b) / 2); }
    }
    last = bnd;
    const errT = (u) => p1 * (1 - Phi(u + 1)) + p2 * Phi((u - mu2) / sd2);   // rule: decide 1 if x < u
    const ymax = Math.max(0.3, 1.1 * Math.max(...xs.map((x) => Math.max(g1(x), g2(x)))));
    top.setLimits([-4, 4.5], [0, ymax]);
    top.clear();
    top.line([[-4, 0], ...xs.map((x) => [x, Math.min(g1(x), g2(x))]), [4.5, 0]], { fill: alpha(C.gray, 0.45), width: 0 });
    // extra error of the threshold rule: where it decides differently from Bayes, |g1 - g2|
    const extra = xs.map((x) => { const rule1 = x < t, bayes1 = g1(x) >= g2(x); return rule1 === bayes1 ? null : [x, Math.min(g1(x), g2(x)), Math.max(g1(x), g2(x))]; });
    let seg = [];
    const flush = () => { if (seg.length > 1) top.line([...seg.map((s) => [s[0], s[1]]), ...seg.slice().reverse().map((s) => [s[0], s[2]])], { fill: alpha(C.red, 0.4), width: 0 }); seg = []; };
    for (const e of extra) { if (e) seg.push(e); else flush(); } flush();
    top.axes();
    top.fn(g1, { color: C.base, width: 2.5 }); top.fn(g2, { color: C.orange, width: 2.5 });
    for (const b of bnd) top.line([[b, 0], [b, ymax]], { color: C.black, width: 2 });
    top.line([[t, 0], [t, ymax]], { color: C.red, width: 2, dash: [6, 4] });
    bot.clear().axes({ yticks: [0, 0.1, 0.2, 0.3, 0.4] });
    bot.line([[-4, bayes], [4.5, bayes]], { color: C.gray, width: 1.5, dash: [5, 4] });
    bot.fn((u) => Math.min(errT(u), 0.4), { color: C.black, width: 2 });
    bot.point(t, Math.min(errT(t), 0.4), { color: C.red, r: 5 });
    bnd.forEach((b, i) => top.tag(b, ymax * (0.97 - 0.12 * i), `x = ${fmt(b, 3)}`, { align: b > 3.2 ? 'right' : 'left', baseline: 'top', size: 11 }));
    bot.tag(-4, bayes, `Bayes error ${fmt(100 * bayes, 3)} %`, { baseline: 'top', size: 11, color: C.gray });
    bot.tag(4.5, 0.4, `t = ${fmt(t)}: ${fmt(100 * errT(t), 3)} % (extra ${fmt(100 * (errT(t) - bayes), 2)} %)`, { align: 'right', baseline: 'top', size: 11, color: C.red });
    ui.readout.textContent = bnd.length > 1 ? 'two Bayes boundaries: no single threshold reaches the Bayes error' : '';
  }
  draw();
}
