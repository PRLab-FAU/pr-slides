// Generative vs. discriminative (slides "Discriminant Analysis" and "Discriminant Analysis (cont.)"): model
// p(y) p(x|y) per class, get the posterior p(y=2|x) by Bayes' rule. Defaults as on the slide: mu = -1 / +1,
// sigma = 0.8, equal priors -> boundary x = 0, posterior = sigmoid(3.125 x).
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, gaussPdf, column } = PR;
  const ui = layout(el, {
    title: 'From class densities to the posterior (Bayes\' rule)',
    caption: 'Blue: p(y=1) p(x|y=1), orange: p(y=2) p(x|y=2) (Gaussians). Gray dashed: the posterior p(y=2|x) = ' +
      'p(y=2) p(x|y=2) / Σ_y p(y) p(x|y). Black: decision boundary where the posterior is 50 %. Drag the class means. ' +
      'Right: the log-odds log p(y=2|x)/p(y=1|x) -- a straight line (logistic regression) for equal variances, a ' +
      'parabola otherwise; the boundaries are its zeros.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 300, xlim: [-4, 4], ylim: [0, 1.05], xlabel: 'x' });
  const lo = new Plot(column(ui.stage), { width: 300, height: 300, xlim: [-4, 4], ylim: [-10, 10], xlabel: 'x', ylabel: 'log-odds' });
  let mu = [-1, 1];
  const s1 = slider(ui.controls, 'σ₁', { min: 0.3, max: 2, step: 0.05, value: 0.8 }, draw);
  const s2 = slider(ui.controls, 'σ₂', { min: 0.3, max: 2, step: 0.05, value: 0.8 }, draw);
  const pr = slider(ui.controls, 'prior p(y=1)', { min: 0.05, max: 0.95, step: 0.05, value: 0.5 }, draw);
  [0, 1].forEach((k) => plot.draggable(() => [mu[k], 0.02], (u) => { mu[k] = u; draw(); }));
  function draw() {
    const sd = [s1.get(), s2.get()], p = [pr.get(), 1 - pr.get()];
    const joint = (k) => (x) => p[k] * gaussPdf(x, mu[k], sd[k]);
    const post = (x) => { const a = joint(0)(x), b = joint(1)(x); return a + b > 0 ? b / (a + b) : (x > (mu[0] + mu[1]) / 2 ? 1 : 0); };
    const peak = Math.max(...[0, 1].map((k) => p[k] / (Math.sqrt(2 * Math.PI) * sd[k])));
    plot.setLimits([-4, 4], [0, Math.max(1.05, 1.05 * peak)]);
    plot.clear(); plot.axes();
    plot.fn(joint(0), { color: C.base, width: 2.5 });
    plot.fn(joint(1), { color: C.orange, width: 2.5 });
    plot.fn(post, { color: C.gray, width: 2, dash: [6, 4] });
    // boundaries: sign changes of log p(y=2) p(x|2) - log p(y=1) p(x|1)
    const g = (x) => Math.log(p[1]) - Math.log(sd[1]) - 0.5 * ((x - mu[1]) / sd[1]) ** 2 - Math.log(p[0]) + Math.log(sd[0]) + 0.5 * ((x - mu[0]) / sd[0]) ** 2;
    const xs = PR.linspace(-4, 4, 801), bd = [];
    for (let i = 1; i < xs.length; i++) if ((g(xs[i - 1]) > 0) !== (g(xs[i]) > 0)) bd.push(xs[i - 1] + (xs[i] - xs[i - 1]) * g(xs[i - 1]) / (g(xs[i - 1]) - g(xs[i])));
    bd.forEach((b) => { plot.line([[b, 0], [b, plot.ylim[1]]], { color: C.black, width: 2 }); plot.point(b, 0.5, { color: C.black, r: 3 }); });
    plot.point(mu[0], 0.02, { color: C.base, label: 'μ₁' });
    plot.point(mu[1], 0.02, { color: C.orange, shape: 's', label: 'μ₂' });
    bd.forEach((b, i) => {                       // tag beside each boundary, kept inside the plot
      const left = i === 0 ? b > -2.4 : b > 2.4;
      plot.tag(b + (left ? -0.08 : 0.08), plot.ylim[1] * 0.97, `x = ${fmt(b)}`, { align: left ? 'right' : 'left', baseline: 'top' });
    });
    // log-odds, clipped to the plot
    lo.clear(); lo.axes();
    lo.line([[-4, 0], [4, 0]], { color: C.gray, width: 1 });
    lo.fn((x) => Math.max(-10, Math.min(10, g(x))), { color: C.black, width: 2.5 });
    bd.forEach((b) => lo.point(b, 0, { color: C.black, r: 4 }));
    // put the label into a corner that the curve does not pass through
    const [cx, cy] = [[-4, 10], [4, 10], [-4, -10], [4, -10]].find(([x, y]) => (y > 0 ? g(x) < 3 : g(x) > -3)) || [-4, 10];
    const at = { align: cx < 0 ? 'left' : 'right', baseline: cy > 0 ? 'top' : 'bottom' }, dy = cy > 0 ? -1.8 : 1.8;
    if (Math.abs(sd[0] - sd[1]) < 1e-9) {
      const w = (mu[1] - mu[0]) / sd[0] ** 2, b0 = (mu[0] ** 2 - mu[1] ** 2) / (2 * sd[0] ** 2) + Math.log(p[1] / p[0]);
      lo.tag(cx, cy, `linear: ${fmt(w, 4)} x ${b0 < 0 ? '−' : '+'} ${fmt(Math.abs(b0))}`, { ...at, size: 12 });
      lo.tag(cx, cy + dy, 'p(y=2|x) = sigmoid(log-odds)', { ...at, size: 10, color: C.gray });
    } else lo.tag(cx, cy, 'quadratic in x', { ...at, size: 12 });
    ui.readout.textContent = bd.length ? '' : 'no boundary in view';
  }
  draw();
}
