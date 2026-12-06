// Generative vs. discriminative modelling (slide "Bayesian Classifier (cont.)" with the two pictures): left, one
// Gaussian per class plus priors, posterior by Bayes rule; right, polynomial logistic regression
// p(y=1|x) = σ(αᵀφ(x)) with all monomials x₁ᵃ x₂ᵇ, a + b ≤ degree, as features φ(x), fitted directly (Newton's method
// with a small L2 penalty). Degree 1 is the linear logistic regression αᵀx + α₀. Both give a posterior, the Bayes rule
// decides with either. Below: training and leave-one-out error / log-likelihood for every degree.
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, button, slider, la, sigmoid, rng, fmt, alpha, trace } = PR;
  const sel = (...a) => { const s = PR.select(...a); s.set(a[3]); return s; };   // select with its initial value set
  const ui = layout(el, {
    title: 'Two ways to the posterior p(y|x)',
    caption: 'Blue dots: class 1, orange squares: class 2 (drag them, or click to add a sample). Top left, generative: a ' +
      'Gaussian per class (ellipses: 1 and 2 std. dev.) and the priors, combined with Bayes rule. Top right, discriminative: ' +
      'only the boundary, logistic regression on all monomials x₁ᵃx₂ᵇ with a + b ≤ degree. Shading: posterior of the ' +
      'decided class; black: p(y=1|x) = 0.5; red rings: training errors. Bottom: for every degree the training (blue) and ' +
      'leave-one-out (orange) error and mean log-likelihood (drawn down to −2.5); the dashed line marks the chosen degree.',
  });
  const opts = { width: 330, height: 300, xlim: [0, 5.2], ylim: [0, 4.2], equal: true, xlabel: 'x₁', ylabel: 'x₂' };
  const G = new Plot(ui.stage, opts), D = new Plot(ui.stage, opts);
  const errT = trace(ui.stage, { width: 330, height: 170, xlabel: 'degree', ylabel: 'error (%)' });
  const llT = trace(ui.stage, { width: 330, height: 170, xlabel: 'degree', ylabel: 'mean log-likelihood' });
  const SLIDE = [[1.0, 1.0, 0], [1.5, 1.6, 0], [0.8, 2.0, 0], [1.9, 0.9, 0], [1.3, 2.6, 0], [2.2, 1.7, 0], [0.7, 1.4, 0], [1.8, 2.2, 0],
    [3.3, 2.4, 1], [3.9, 3.0, 1], [3.0, 3.3, 1], [4.2, 2.2, 1], [3.6, 3.7, 1], [4.4, 3.4, 1], [2.9, 2.7, 1], [3.8, 2.6, 1]];
  const noisy = () => {   // few overlapping samples: two Gaussians with std. dev. 0.75
    const r = rng(7), out = [];
    for (let k = 0; k < 2; k++) for (let i = 0; i < 9; i++) {
      const p = r.gauss2(k ? [3.2, 2.6] : [2.0, 1.7], [[0.56, 0], [0, 0.56]]);
      out.push([Math.min(5, Math.max(0.2, p[0])), Math.min(4, Math.max(0.2, p[1])), k]);
    }
    return out;
  };
  let X = SLIDE.map((p) => [...p]);
  const MAXD = 6;
  const deg = slider(ui.controls, 'degree of the logistic regression', { min: 1, max: MAXD, step: 1, value: 1, format: (v) => v.toFixed(0) }, draw);
  const cls = sel(ui.controls, 'add class', [['0', 'class 1 (blue)'], ['1', 'class 2 (orange)']], '0');
  button(ui.controls, 'Slide data', () => { X = SLIDE.map((p) => [...p]); redrag(); draw(); });
  button(ui.controls, 'Few noisy samples', () => { X = noisy(); redrag(); draw(); });
  for (const P of [G, D]) P.onClick((u, v) => { X.push([u, v, +cls.get()]); redrag(); draw(); });
  function redrag() { for (const P of [G, D]) { P.draggables = []; X.forEach((p) => P.draggable(() => [p[0], p[1]], (u, v) => { p[0] = u; p[1] = v; draw(); })); } }
  function generative() {
    return [0, 1].map((k) => {
      const S = X.filter((p) => p[2] === k).map((p) => [p[0], p[1]]);
      if (S.length < 2) return null;
      const mu = la.mean(S), Sg = la.cov(S, mu); Sg[0][0] += 0.02; Sg[1][1] += 0.02;   // small regularizer
      return { prior: S.length / X.length, mu, S: Sg };
    });
  }
  // features: monomials s₁ᵃ s₂ᵇ (a + b ≤ d) of the coordinates centred and scaled to [-1, 1] over the plot, each monomial
  // divided by its root mean square over the samples, so that all features -- also high powers -- are of order 1 (well
  // conditioned, and the penalty treats every degree alike); the last feature is the constant 1 (bias α₀, not penalized)
  const EXP = []; for (let t = 1; t <= MAXD; t++) for (let a = t; a >= 0; a--) EXP.push([a, t - a]);
  const mono = (x) => { const s1 = (x[0] - 2.6) / 2.6, s2 = (x[1] - 2.1) / 2.1; return EXP.map(([a, b]) => s1 ** a * s2 ** b); };
  let SC = EXP.map(() => 1);   // RMS of every monomial over the current samples
  function rescale() { const M = X.map(mono); SC = EXP.map((_, j) => Math.sqrt(M.reduce((s, f) => s + f[j] * f[j], 0) / Math.max(1, M.length)) || 1); }
  const expOf = (d) => EXP.map((e, j) => [e, j]).filter(([[a, b]]) => a + b <= d).map(([, j]) => j);   // indices of the monomials
  function phi(x, E) { const m = mono(x), f = E.map((j) => m[j] / SC[j]); f.push(1); return f; }
  const LAM = 0.01;
  // Newton's method on the penalized negative log-likelihood J(α) = -Σ log p(y_i|x_i) + λ/2 |α|² (step halving if J grows)
  function fitLogistic(F, Y, w0 = null) {
    const n = F[0].length; let w = w0 ? [...w0] : new Array(n).fill(0);
    const J = (v) => { let s = 0; for (let i = 0; i < F.length; i++) { const z = la.dot(v, F[i]); s += Y[i] ? Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)); } for (let j = 0; j < n - 1; j++) s += LAM / 2 * v[j] * v[j]; return s; };
    let jw = J(w);
    for (let it = 0; it < 40; it++) {
      const g = w.map((v, j) => (j < n - 1 ? LAM * v : 0)), H = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? (i < n - 1 ? LAM : 1e-6) : 0)));
      for (let i = 0; i < F.length; i++) {
        const f = F[i], p = sigmoid(la.dot(w, f)), r = p - Y[i], q = p * (1 - p);
        for (let a = 0; a < n; a++) { g[a] += r * f[a]; const qa = q * f[a], Ha = H[a]; for (let b = 0; b <= a; b++) Ha[b] += qa * f[b]; }
      }
      for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) H[a][b] = H[b][a];
      let step; try { step = la.solve(H, g); } catch (e) { break; }
      if (!step.every(Number.isFinite)) break;
      let t = 1, wn = w, jn = Infinity;
      for (let h = 0; h < 20; h++) { wn = w.map((v, j) => v - t * step[j]); jn = J(wn); if (jn <= jw + 1e-12) break; t /= 2; }
      if (!(jn <= jw + 1e-12)) break;
      const done = Math.max(...step.map(Math.abs)) * t < 1e-7;
      w = wn; jw = jn;
      if (done) break;
    }
    return w;
  }
  const logp = (w, f, y) => { const z = la.dot(w, f); return y ? -Math.log1p(Math.exp(-z)) : -Math.log1p(Math.exp(z)); };
  // all degrees: fit on all samples (training error, log-likelihood) and leave one out (how well it generalizes)
  function allDegrees() {
    rescale();
    const Y = X.map((p) => (p[2] === 0 ? 1 : 0)), m = X.length, out = [];
    for (let d = 1; d <= MAXD; d++) {
      const E = expOf(d), F = X.map((p) => phi(p, E)), w = fitLogistic(F, Y);
      let tr = 0, ll = 0, loo = 0, lloo = 0;
      for (let i = 0; i < m; i++) { if ((la.dot(w, F[i]) >= 0 ? 1 : 0) !== Y[i]) tr++; ll += logp(w, F[i], Y[i]); }
      if (m > 2) for (let i = 0; i < m; i++) {
        const wi = fitLogistic(F.filter((_, j) => j !== i), Y.filter((_, j) => j !== i), w);
        if ((la.dot(wi, F[i]) >= 0 ? 1 : 0) !== Y[i]) loo++;
        lloo += logp(wi, F[i], Y[i]);
      }
      out.push({ d, E, w, n: E.length + 1, tr: 100 * tr / m, ll: ll / m, loo: 100 * loo / m, lloo: lloo / m, ntr: tr });
    }
    return out;
  }
  function draw() {
    const gm = generative(), R = allDegrees(), d = Math.round(deg.get()), cur = R[d - 1];
    const postG = gm[0] && gm[1] ? (x) => { const a = gm[0].prior * PR.gauss2Pdf(x, gm[0].mu, gm[0].S), b = gm[1].prior * PR.gauss2Pdf(x, gm[1].mu, gm[1].S); return a + b > 0 ? a / (a + b) : 0.5; } : () => 0.5;
    const postD = (x) => sigmoid(la.dot(cur.w, phi(x, cur.E)));
    const errG = X.filter((p) => (postG(p) >= 0.5 ? 0 : 1) !== p[2]).length;
    for (const [P, post] of [[G, postG], [D, postD]]) {
      P.clear();
      P.field((u, v) => { const p = post([u, v]); return alpha(p >= 0.5 ? CLASS[0] : CLASS[1], 0.05 + 0.3 * Math.abs(2 * p - 1)); }, 6);
      P.axes();
      P.contour((u, v) => post([u, v]) - 0.5, 0, { color: C.black, width: 2, n: 70 });
      for (const p of X) P.point(p[0], p[1], { color: CLASS[p[2]], shape: p[2] ? 's' : 'o', r: 4.5, ring: (post(p) >= 0.5 ? 0 : 1) !== p[2] ? C.red : null });
    }
    if (gm[0] && gm[1]) for (let k = 0; k < 2; k++) for (const s of [1, 2]) G.ellipse(gm[k].mu, gm[k].S, s, { color: CLASS[k], width: s === 1 ? 2 : 1 });
    G.tag(G.xlim[0], G.ylim[1], `generative: 11 parameters, ${errG} errors`, { baseline: 'top', size: 12 });
    D.tag(D.xlim[0], D.ylim[1], `degree ${d}: ${cur.n} parameters, ${cur.ntr} errors`, { baseline: 'top', size: 12 });
    // ---- the effect of the degree: training vs. leave-one-out
    const ymaxE = Math.max(30, Math.ceil(Math.max(...R.map((r) => Math.max(r.tr, r.loo))) * 1.6 / 10) * 10);
    errT.update([{ points: R.map((r) => [r.d, r.tr]), color: C.base }, { points: R.map((r) => [r.d, r.loo]), color: C.orange }], { xlim: [1, MAXD], ylim: [0, ymaxE], mark: d });
    const ep = errT.plot;
    ep.tag(1, ymaxE, 'training', { color: C.base, baseline: 'top', size: 10 });
    ep.tag(1, ymaxE * 0.86, 'leave-one-out', { color: C.orange, baseline: 'top', size: 10 });
    ep.tag(MAXD, ymaxE, `training ${fmt(cur.tr, 2)} %, l-o-o ${fmt(cur.loo, 2)} %`, { align: 'right', baseline: 'top', size: 10 });
    const lo = Math.min(-0.2, ...R.map((r) => Math.max(r.lloo, -2.5)), ...R.map((r) => r.ll)) * 1.1;
    llT.update([{ points: R.map((r) => [r.d, r.ll]), color: C.base }, { points: R.map((r) => [r.d, Math.max(r.lloo, -2.5)]), color: C.orange }], { xlim: [1, MAXD], ylim: [lo, -lo * 0.3], mark: d });
    llT.plot.tag(MAXD, -lo * 0.3, `training ${fmt(cur.ll, 2)}, l-o-o ${fmt(cur.lloo, 2)}`, { align: 'right', baseline: 'top', size: 10 });
    ui.readout.textContent = '';
  }
  redrag(); draw();
}
