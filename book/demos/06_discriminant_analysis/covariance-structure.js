// Same model, different structure of the covariance matrix (slides "Gaussian Classifier (cont.)": facts about
// Gaussian classifiers; Sigma = I -> nearest mean, diagonal -> naive Bayes, full -> Gaussian classifier;
// one shared Sigma -> linear, class-wise Sigma_y -> quadratic boundaries). ML estimates, equal priors.
export function mount(el, PR) {
  const { C, Plot, layout, select, slider, button, rng, la, fmt, alpha, bars, column } = PR;
  const ui = layout(el, {
    title: 'Gaussian classifier: which covariance structure?',
    caption: 'Three classes (blue dots, orange squares, green dots). Shading: decision regions, black: ' +
      'boundaries, ellipses: 1σ contours of the estimated class models. Choose the structure of Σ and whether it is ' +
      'shared by all classes. Right: number of parameters (dark: means, light: covariance) and training error of all six ' +
      'choices; the current one is highlighted.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 360, xlim: [-4, 4], ylim: [-3.3, 3.3], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const col = column(ui.stage);
  const pb = bars(col, { width: 310, height: 180, ylabel: 'parameters' });
  const eb = bars(col, { width: 310, height: 180, ylabel: 'training errors' });
  const STRUCTS = [['I', 'I'], ['diag', 'diag'], ['full', 'full']], SHARES = [['shared', 'one Σ'], ['class', 'Σ_y']];
  const struct = select(ui.controls, 'Σ', [['I', 'identity (nearest mean)'], ['diag', 'diagonal (naive Bayes)'], ['full', 'full']], 'full', () => { fit(); draw(); });
  const share = select(ui.controls, 'sharing', [['shared', 'one Σ for all classes'], ['class', 'class-wise Σ_y']], 'class', () => { fit(); draw(); });
  const m = slider(ui.controls, 'samples per class', { min: 5, max: 100, step: 1, value: 40 }, () => { sample(); fit(); draw(); });
  let seed = 5;
  button(ui.controls, 'New data', () => { seed++; sample(); fit(); draw(); });
  const TRUE = [
    { mu: [-1.5, 1], S: [[0.5, 0.3], [0.3, 0.4]] },
    { mu: [1.5, 1.2], S: [[0.8, -0.4], [-0.4, 0.6]] },
    { mu: [0, -1.5], S: [[1.2, 0], [0, 0.25]] },
  ];
  let data = [], model = [];
  function sample() { const g = rng(seed); data = TRUE.map((c) => Array.from({ length: m.get() }, () => g.gauss2(c.mu, c.S))); }
  function fit() { model = fitModel(struct.get(), share.get()); }
  function fitModel(st, sh) {
    const means = data.map((X) => la.mean(X));
    const cw = data.map((X, k) => la.cov(X, means[k]));
    const n = data.reduce((s, X) => s + X.length, 0);
    const pooled = [[0, 0], [0, 0]];
    cw.forEach((S, k) => { for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) pooled[i][j] += S[i][j] * data[k].length / n; });
    return means.map((mu, k) => {
      let S = sh === 'shared' ? pooled : cw[k];
      if (st === 'I') S = [[1, 0], [0, 1]];
      else if (st === 'diag') S = [[S[0][0], 0], [0, S[1][1]]];
      S = [[S[0][0] + 1e-6, S[0][1]], [S[1][0], S[1][1] + 1e-6]];
      const det = la.det2(S);
      return { mu, S, Si: [[S[1][1] / det, -S[0][1] / det], [-S[1][0] / det, S[0][0] / det]], ld: Math.log(det) };
    });
  }
  const score = (c, x, y) => { const a = x - c.mu[0], b = y - c.mu[1]; return -0.5 * (a * (c.Si[0][0] * a + c.Si[0][1] * b) + b * (c.Si[1][0] * a + c.Si[1][1] * b)) - 0.5 * c.ld; };
  function label(x, y, M = model) { let best = 0, bv = -Infinity; M.forEach((c, k) => { const v = score(c, x, y); if (v > bv) { bv = v; best = k; } }); return best; }
  function draw() {
    plot.clear();
    const dx = (plot.xlim[1] - plot.xlim[0]) / (plot.W - 2 * plot.m) * 3;
    plot.field((x, y) => { const k = label(x, y); return k !== label(x + dx, y) || k !== label(x, y - dx) ? C.black : alpha(PR.CLASS[k], 0.17); }, 3);
    plot.axes({ grid: false });
    data.forEach((X, k) => X.forEach((p) => plot.point(p[0], p[1], { color: PR.CLASS[k], shape: k === 1 ? 's' : 'o', r: 3.5 })));
    model.forEach((c, k) => { plot.ellipse(c.mu, c.S, 1, { color: PR.CLASS[k], width: 2.5 }); plot.point(c.mu[0], c.mu[1], { color: C.black, shape: '+', r: 6 }); });
    // all six combinations: parameters (means + covariance) and training errors
    const items = [], errs = [];
    for (const [sh, shName] of SHARES) for (const [st, stName] of STRUCTS) {
      const M = fitModel(st, sh), cur = st === struct.get() && sh === share.get();
      let err = 0;
      data.forEach((X, k) => X.forEach((p) => { if (label(p[0], p[1], M) !== k) err++; }));
      const cov = st === 'I' ? 0 : (st === 'diag' ? 2 : 3) * (sh === 'shared' ? 1 : 3);
      const c = cur ? C.base : C.lightgray;
      items.push({ label: stName, sub: shName, parts: [[6, cur ? C.blue : C.gray], [cov, c]], highlight: cur });
      errs.push({ label: stName, sub: shName, value: err, color: cur ? C.red : C.lightgray, highlight: cur });
    }
    eb.plot.ylabel = `training errors (of ${3 * m.get()})`;
    pb.update(items); eb.update(errs);
    const st = struct.get(), kind = st === 'I' || share.get() === 'shared' ? 'linear' : 'quadratic';
    plot.tag(plot.xlim[0], plot.ylim[1], `boundaries: ${kind}`, { baseline: 'top', size: 12 });
    ui.readout.textContent = '';
  }
  sample(); fit(); draw();
}
