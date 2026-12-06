// Why other classifiers? (Geek Break "(1/2) We only have samples", "(2/2) Two kinds of error"): the Bayes rule with
// priors, means and standard deviations estimated from m samples. True classes: p(y=1) = 0.7, N(x; -1, 1) and
// p(y=2) = 0.3, N(x; 1.5, 1); Bayes error 9.36 %.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'The Bayes rule with estimated densities',
    caption: 'Top: true p(y) p(x|y) (solid) and the fitted ones (dashed; prior = share of samples, mean and std. dev. per ' +
      'class); ticks: the training samples. Gray line: the true boundary 0.59, black dashed: the fitted boundaries. Bottom: ' +
      'mean true error over 200 training sets for each m = Bayes error (gray) + estimation error (orange); black ring: ' +
      'the training set on top.',
  });
  const top = new Plot(ui.stage, { width: 460, height: 230, xlim: [-4, 4.5], ylim: [-0.05, 0.6], xlabel: 'x', ylabel: 'p(y) p(x|y)' });
  const bot = new Plot(ui.stage, { width: 460, height: 190, xlim: [0, 6], ylim: [0, 0.2], ylabel: 'test error' });
  const MS = [10, 20, 30, 50, 100, 1000];
  const mi = slider(ui.controls, 'training samples m', { min: 0, max: MS.length - 1, step: 1, value: 0, format: (v) => String(MS[v]) }, newSet);
  button(ui.controls, 'New training set', newSet);
  const N = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (Math.sqrt(2 * Math.PI) * s);
  const T = { p: 0.7, m: [-1, 1.5], s: [1, 1] };
  const g = (M, k, x) => (k ? 1 - M.p : M.p) * N(x, M.m[k], M.s[k]);
  const GRID = Array.from({ length: 701 }, (_, i) => -6 + i * 0.02);
  // true error of the rule "decide the larger fitted curve"
  const trueError = (M) => GRID.reduce((s, x) => s + (g(M, 0, x) >= g(M, 1, x) ? g(T, 1, x) : g(T, 0, x)) * 0.02, 0);
  const BAYES = trueError(T);
  function draw1(r, m) {   // training set with at least 2 samples per class (as on the slide)
    for (;;) {
      const X = Array.from({ length: m }, () => (r() < T.p ? [r.normal(-1, 1), 0] : [r.normal(1.5, 1), 1]));
      const S = [0, 1].map((k) => X.filter((x) => x[1] === k).map((x) => x[0]));
      if (!(m >= 4)) return draw1(r, 10);
      if (S[0].length < 2 || S[1].length < 2) continue;
      const mu = S.map((v) => v.reduce((a, b) => a + b, 0) / v.length);
      const sd = S.map((v, k) => Math.sqrt(v.reduce((a, b) => a + (b - mu[k]) ** 2, 0) / v.length));
      return { X, M: { p: S[0].length / m, m: mu, s: sd.map((v) => Math.max(v, 0.05)) } };
    }
  }
  const r0 = rng(1), avg = MS.map((m) => { let s = 0; for (let i = 0; i < 200; i++) s += trueError(draw1(r0, m).M); return s / 200; });
  let seed = 2, cur = null;
  function newSet() { cur = draw1(rng(++seed), MS[Math.round(mi.get())]); draw(); }
  function draw() {
    const { X, M } = cur, err = trueError(M);
    const ymax = Math.min(1.5, Math.max(0.35, 1.1 * Math.max(...GRID.map((x) => Math.max(g(M, 0, x), g(M, 1, x))))));
    top.setLimits([-4, 4.5], [-0.06 * ymax, ymax]);
    top.clear().axes();
    for (let k = 0; k < 2; k++) {
      top.fn((x) => g(T, k, x), { color: PR.CLASS[k], width: 2.5 });
      top.fn((x) => g(M, k, x), { color: PR.CLASS[k], width: 2, dash: [6, 4] }, 600);
    }
    for (const [x, k] of X.slice(0, 300)) top.line([[x, -0.055 * ymax], [x, -0.015 * ymax]], { color: PR.CLASS[k], width: 1.5 });
    top.line([[0.589, 0], [0.589, ymax]], { color: C.gray, width: 2 });
    const bnd = [];
    for (let i = 0; i < 425; i++) { const a = -4 + i * 0.02, b = a + 0.02; if ((g(M, 0, a) - g(M, 1, a)) * (g(M, 0, b) - g(M, 1, b)) < 0) bnd.push((a + b) / 2); }
    for (const b of bnd) top.line([[b, 0], [b, ymax]], { color: C.black, width: 2, dash: [6, 4] });
    bot.clear().axes({ xticks: [], yticks: [0, 0.05, 0.1, 0.15, 0.2] });
    avg.forEach((e, i) => {
      bot.line([[i + 0.2, 0], [i + 0.2, BAYES], [i + 0.8, BAYES], [i + 0.8, 0]], { fill: alpha(C.gray, 0.5), width: 0 });
      bot.line([[i + 0.2, BAYES], [i + 0.2, Math.min(e, 0.2)], [i + 0.8, Math.min(e, 0.2)], [i + 0.8, BAYES]], { fill: alpha(C.orange, 0.8), width: 0 });
      bot.text(i + 0.5, Math.min(e, 0.19) + 0.008, fmt(100 * e, 3), { align: 'center', size: 11 });
      bot.text(i + 0.5, -0.012, 'm = ' + MS[i], { align: 'center', size: 11 });
    });
    bot.point(Math.round(mi.get()) + 0.5, Math.min(err, 0.2), { color: C.black, shape: 'ring', r: 7 });
    bnd.forEach((b, i) => top.tag(b, ymax * (0.97 - 0.11 * i), fmt(b, 3), { align: b > 3 ? 'right' : 'left', baseline: 'top', size: 10 }));
    bot.line([[0, BAYES], [6, BAYES]], { color: C.gray, width: 1, dash: [4, 3] });
    bot.tag(6, 0.2, `this set: ${fmt(100 * err, 3)} %  (Bayes error ${fmt(100 * BAYES, 3)} %)`, { align: 'right', baseline: 'top', size: 11 });
    ui.readout.textContent = `fitted: prior ${fmt(M.p, 2)}, means ${fmt(M.m[0], 2)} / ${fmt(M.m[1], 2)}, std. dev. ${fmt(M.s[0], 2)} / ${fmt(M.s[1], 2)}`;
  }
  newSet();
}
