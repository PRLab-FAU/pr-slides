// Unequal costs move the threshold (slide "Unequal Costs Move the Threshold"): decide y = 1 iff
// p(y=1|x) > θ = l(1,2) / (l(1,2) + l(2,1)); classes N(x; -1, 1) and N(x; 1.5, 1).
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Costs act like priors: the posterior threshold θ',
    caption: 'Top: posterior p(y=1|x) (blue), the threshold θ (blue dashed) and θ = 0.5 (gray). Green band: here the ' +
      'decision flips compared with equal costs. Bottom: the expected loss (risk) of the rule "decide 1 if x < t" -- ' +
      'its minimum lies exactly at the boundary found with θ.',
  });
  const top = new Plot(ui.stage, { width: 460, height: 220, xlim: [-3, 3.5], ylim: [0, 1.05], xlabel: 'x', ylabel: 'p(y=1|x)' });
  const bot = new Plot(ui.stage, { width: 460, height: 180, xlim: [-3, 3.5], ylim: [0, 1], xlabel: 't', ylabel: 'risk' });
  const l21 = slider(ui.controls, 'l(2,1): decide 2, truth 1', { min: -1, max: 1, step: 0.01, value: Math.log10(4), format: (v) => fmt(10 ** v, 3) }, draw);
  const l12 = slider(ui.controls, 'l(1,2): decide 1, truth 2', { min: -1, max: 1, step: 0.01, value: 0, format: (v) => fmt(10 ** v, 3) }, draw);
  const pr = slider(ui.controls, 'prior p(y=1)', { min: 0.05, max: 0.95, step: 0.01, value: 0.5 }, draw);
  const Phi = (x) => { const t = 1 / (1 + 0.2316419 * Math.abs(x)), d = 0.3989422804 * Math.exp(-x * x / 2); const p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return x > 0 ? 1 - p : p; };
  function draw() {
    const a = 10 ** l12.get(), b = 10 ** l21.get(), p1 = pr.get(), p2 = 1 - p1, th = a / (a + b);
    // log N(x;1.5,1) - log N(x;-1,1) = 2.5 x - 0.625
    const post = (x) => 1 / (1 + (p2 / p1) * Math.exp(2.5 * x - 0.625));
    const xAt = (q) => (0.625 + Math.log((1 / q - 1) * p1 / p2)) / 2.5;     // posterior = q
    const x05 = xAt(0.5), xth = xAt(th);
    const risk = (t) => b * p1 * (1 - Phi(t + 1)) + a * p2 * Phi(t - 1.5);
    top.clear();
    const lo = Math.max(-3, Math.min(x05, xth)), hi = Math.min(3.5, Math.max(x05, xth));
    if (hi > lo) top.line([[lo, 0], [hi, 0], [hi, 1.05], [lo, 1.05]], { fill: alpha(C.green, 0.25), width: 0 });
    top.axes({ yticks: [0, 0.5, 1] });
    top.line([[-3, 0.5], [3.5, 0.5]], { color: C.gray, width: 1 });
    top.line([[-3, th], [3.5, th]], { color: C.base, width: 2, dash: [6, 4] });
    top.fn(post, { color: C.base, width: 2.5 });
    if (xth > -3 && xth < 3.5) top.line([[xth, 0], [xth, 1.05]], { color: C.black, width: 2 });
    top.text(3.4, th + 0.05, 'θ = ' + fmt(th, 3), { align: 'right', color: C.base });
    const rmax = Math.max(...Array.from({ length: 66 }, (_, i) => risk(-3 + i * 0.1)));
    bot.setLimits([-3, 3.5], [0, rmax * 1.1]);
    bot.clear().axes();
    bot.fn(risk, { color: C.black, width: 2 });
    if (xth > -3 && xth < 3.5) { bot.line([[xth, 0], [xth, rmax * 1.1]], { color: C.black, width: 1, dash: [4, 4] }); bot.point(xth, risk(xth), { color: C.red, r: 5 }); }
    // the posterior falls from left to right: free space at the top right and the bottom left of each boundary
    const tr = { baseline: 'top', align: 'left' }, bl = { baseline: 'bottom', align: 'right' }, up = xth >= x05;
    if (xth > -3 && xth < 3.5) top.tag(xth, up ? 1.03 : 0.02, `x = ${fmt(xth, 3)}`, { ...(up ? tr : bl), size: 11 });
    if (Math.abs(xth - x05) > 0.05 && x05 > -3 && x05 < 3.5) top.tag(x05, up ? 0.02 : 1.03, `θ = 0.5: x = ${fmt(x05, 3)}`, { ...(up ? bl : tr), size: 10, color: C.gray });
    if (xth > -3 && xth < 3.5) bot.tag(xth, risk(xth), ` minimal risk ${fmt(risk(xth), 3)}`, { baseline: 'top', size: 11, color: C.red });
    ui.readout.textContent = `θ = l(1,2)/(l(1,2) + l(2,1)) = ${fmt(a, 3)}/(${fmt(a, 3)} + ${fmt(b, 3)}) = ${fmt(th, 3)}`;
  }
  draw();
}
