// Three stripes: where PCA fails (slide "Three Stripes: Where PCA Fails"). K = 3 classes N(μ_k, diag(σ_along², σ_across²)),
// μ_k = (0, −s), (0, 0), (0, s). PCA: top eigenvector of the total covariance Σ_intra + Σ_inter;
// LDA: top eigenvector of Σ_intra⁻¹ Σ_inter.
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, rng, la, fmt, alpha, gaussPdf, bars, column } = PR;
  const ui = layout(el, {
    title: 'Three stripes: the direction of largest variance can be useless',
    caption: 'Left: three classes (colours), each a stripe. Gray: the first principal axis (PCA, no labels), blue: the first LDA axis. ' +
      'Right: the class densities projected onto the PCA axis and onto the LDA axis, and the Fisher ratio aᵀΣ_inter a / aᵀΣ_intra a ' +
      'of both axes. Change the stripe shape and spacing.',
  });
  const L = new Plot(ui.stage, { width: 360, height: 360, xlim: [-9, 9], ylim: [-5, 5], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const right = column(ui.stage);
  const P1 = new Plot(right, { width: 320, height: 135, xlim: [-12, 12], ylim: [0, 1], xlabel: 'projection on PCA axis' });
  const P2 = new Plot(right, { width: 320, height: 135, xlim: [-4, 4], ylim: [0, 1], xlabel: 'projection on LDA axis' });
  const FR = bars(right, { width: 320, height: 160, ylabel: 'Fisher ratio' });
  // fewer y ticks in the small bar chart (about four intervals)
  const nice = ([a, b], n = 4) => { const raw = (b - a) / n, p = 10 ** Math.floor(Math.log10(raw)), st = [1, 2, 5, 10].map((q) => q * p).find((v) => v >= raw); const out = []; for (let t = Math.ceil(a / st) * st; t <= b + 1e-9; t += st) out.push(+t.toFixed(10)); return out; };
  const ax0 = FR.plot.axes.bind(FR.plot);
  FR.plot.axes = (o = {}) => ax0({ ...o, yticks: FR.plot.ylim[1] < 1e-6 ? [0] : nice(FR.plot.ylim) });
  const sa = slider(ui.controls, 'σ along', { min: 0.3, max: 5, step: 0.1, value: 4 }, draw);
  const sc = slider(ui.controls, 'σ across', { min: 0.1, max: 1.5, step: 0.05, value: 0.3 }, draw);
  const sp = slider(ui.controls, 'spacing s', { min: 0, max: 3, step: 0.1, value: 1.5 }, draw);
  const r0 = rng(2), Z = Array.from({ length: 3 }, () => Array.from({ length: 40 }, () => [r0.normal(), r0.normal()]));
  // top eigenvector of A⁻¹B (A symmetric positive definite) by whitening: M = A^(-1/2) B A^(-1/2)
  function genEig(A, B) {
    const { values, vectors } = la.eigSym(A);
    const W = la.matmul(la.T(vectors), vectors.map((v, i) => la.scale(v, 1 / Math.sqrt(values[i]))));   // A^(-1/2)
    const E = la.eigSym(la.matmul(W, la.matmul(B, W)));
    const a = la.matvec(W, E.vectors[0]);
    return { dir: la.scale(a, 1 / Math.hypot(...a)), val: E.values[0] };
  }
  function draw() {
    const s = sp.get(), mus = [[0, -s], [0, 0], [0, s]];
    const Sin = [[sa.get() ** 2, 0], [0, sc.get() ** 2]], Sb = la.cov(mus, [0, 0]);
    const St = la.add(Sin.flat(), Sb.flat()), Stot = [[St[0], St[1]], [St[2], St[3]]];
    const pca = la.eigSym(Stot).vectors[0], lda = genEig(Sin, Sb);
    const ldaDir = s > 0 ? lda.dir : [0, 1];
    L.clear(); L.axes();
    mus.forEach((m, k) => Z[k].forEach((z) => L.point(m[0] + sa.get() * z[0], m[1] + sc.get() * z[1], { color: alpha(CLASS[k], .7), r: 2.5 })));
    L.line([la.scale(pca, -12), la.scale(pca, 12)], { color: C.gray, width: 2.5, dash: [6, 4] });
    L.line([la.scale(ldaDir, -12), la.scale(ldaDir, 12)], { color: C.blue, width: 2.5 });
    function panel(P, r) {
      const sd = Math.sqrt(la.dot(r, la.matvec(Sin, r))), pm = mus.map((m) => la.dot(r, m));
      const span = Math.max(...pm.map(Math.abs)) + 3.5 * sd;
      P.setLimits([-span, span], [0, 0.5 / sd]); P.clear(); P.axes({ grid: false, yticks: [] });
      pm.forEach((m, k) => P.fn((x) => gaussPdf(x, m, sd), { color: CLASS[k], width: 2, fill: alpha(CLASS[k], .15) }));
      const J = la.dot(r, la.matvec(Sb, r)) / (sd * sd);
      return J;
    }
    const Jp = panel(P1, pca), Jl = panel(P2, ldaDir);
    const z = (v) => (v < 1e-9 ? 0 : v);   // round-off for s = 0
    FR.update([{ label: 'PCA axis', value: z(Jp), color: C.gray }, { label: 'LDA axis', value: z(Jl), color: C.blue, highlight: true }]);
    L.tag(L.xlim[0], L.ylim[1], `total variance: x₁ ${fmt(Stot[0][0])}, x₂ ${fmt(Stot[1][1])}`, { baseline: 'top', size: 10 });
    ui.readout.textContent = '';
  }
  draw();
}
