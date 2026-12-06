// Generative vs. discriminative modelling (slide "Bayesian Classifier (cont.)" with the two pictures): left, one
// Gaussian per class plus priors, posterior by Bayes rule; right, logistic regression p(y=1|x) = σ(αᵀx + α₀) fitted
// directly (Newton's method). Both give a posterior, the Bayes rule decides with either.
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, button, la, sigmoid, fmt, alpha } = PR;
  const sel = (...a) => { const s = PR.select(...a); s.set(a[3]); return s; };   // select with its initial value set
  const ui = layout(el, {
    title: 'Two ways to the posterior p(y|x)',
    caption: 'Blue dots: class 1, orange squares: class 2 (drag them, or click to add a sample). Left, generative: a Gaussian ' +
      'per class (ellipses: 1 and 2 std. dev.) and the priors, combined with Bayes rule. Right, discriminative: only the ' +
      'boundary, logistic regression. Shading: posterior of the decided class; black: p(y=1|x) = 0.5.',
  });
  const opts = { width: 330, height: 300, xlim: [0, 5.2], ylim: [0, 4.2], equal: true, xlabel: 'x₁', ylabel: 'x₂' };
  const G = new Plot(ui.stage, opts), D = new Plot(ui.stage, opts);
  const SLIDE = [[1.0, 1.0, 0], [1.5, 1.6, 0], [0.8, 2.0, 0], [1.9, 0.9, 0], [1.3, 2.6, 0], [2.2, 1.7, 0], [0.7, 1.4, 0], [1.8, 2.2, 0],
    [3.3, 2.4, 1], [3.9, 3.0, 1], [3.0, 3.3, 1], [4.2, 2.2, 1], [3.6, 3.7, 1], [4.4, 3.4, 1], [2.9, 2.7, 1], [3.8, 2.6, 1]];
  let X = SLIDE.map((p) => [...p]);
  const cls = sel(ui.controls, 'add class', [['0', 'class 1 (blue)'], ['1', 'class 2 (orange)']], '0');
  button(ui.controls, 'Slide data', () => { X = SLIDE.map((p) => [...p]); redrag(); draw(); });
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
  function logistic() {   // Newton's method on the log-likelihood (+ small L2 penalty, so separable data stay finite)
    let w = [0, 0, 0]; const lam = 0.01;
    for (let it = 0; it < 25; it++) {
      const g = [lam * w[0], lam * w[1], 0], H = [[lam, 0, 0], [0, lam, 0], [0, 0, 1e-6]];
      for (const [a, b, k] of X) {
        const x = [a, b, 1], y = k === 0 ? 1 : 0, p = sigmoid(la.dot(w, x));
        for (let i = 0; i < 3; i++) { g[i] += (p - y) * x[i]; for (let j = 0; j < 3; j++) H[i][j] += p * (1 - p) * x[i] * x[j]; }
      }
      let step; try { step = la.solve(H, g); } catch (e) { break; }
      w = la.sub(w, step);
    }
    return w;
  }
  function draw() {
    const gm = generative(), w = logistic();
    const postG = gm[0] && gm[1] ? (x) => { const a = gm[0].prior * PR.gauss2Pdf(x, gm[0].mu, gm[0].S), b = gm[1].prior * PR.gauss2Pdf(x, gm[1].mu, gm[1].S); return a + b > 0 ? a / (a + b) : 0.5; } : () => 0.5;
    const postD = (x) => sigmoid(w[0] * x[0] + w[1] * x[1] + w[2]);
    for (const [P, post] of [[G, postG], [D, postD]]) {
      P.clear();
      P.field((u, v) => { const p = post([u, v]); return alpha(p >= 0.5 ? CLASS[0] : CLASS[1], 0.05 + 0.3 * Math.abs(2 * p - 1)); }, 6);
      P.axes();
      P.contour((u, v) => post([u, v]) - 0.5, 0, { color: C.black, width: 2, n: 70 });
      for (const p of X) P.point(p[0], p[1], { color: CLASS[p[2]], shape: p[2] ? 's' : 'o', r: 4.5 });
    }
    if (gm[0] && gm[1]) for (let k = 0; k < 2; k++) for (const s of [1, 2]) G.ellipse(gm[k].mu, gm[k].S, s, { color: CLASS[k], width: s === 1 ? 2 : 1 });
    G.text(0.1, 4.0, 'generative', { size: 13 }); D.text(0.1, 4.0, 'discriminative', { size: 13 });
    const errG = X.filter((p) => (postG(p) >= 0.5 ? 0 : 1) !== p[2]).length, errD = X.filter((p) => (postD(p) >= 0.5 ? 0 : 1) !== p[2]).length;
    ui.readout.textContent = `generative: 2 priors (1 free) + 2 means + 2 covariances = 11 parameters, ${errG} training errors;  ` +
      `discriminative: α = (${fmt(w[0], 3)}, ${fmt(w[1], 3)}), α₀ = ${fmt(w[2], 3)}: 3 parameters, ${errD} training errors`;
  }
  redrag(); draw();
}
