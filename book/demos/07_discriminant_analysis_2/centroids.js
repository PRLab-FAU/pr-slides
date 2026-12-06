// Rank-reduced LDA (slides "Rank Reduced Linear Discriminant Analysis", "Keeping the Centroids Apart"):
// K = 3 sphered class centroids (shared covariance I), a projection line with direction r; the spread of the
// projected centroids is r^T Σ_inter r, largest along the principal axis of Σ_inter.
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, button, la, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Keeping the centroids apart: PCA of the sphered class means',
    caption: 'Sphered space: every class has covariance I (circles: 1σ). Drag the centroids μ\'₁, μ\'₂, μ\'₃; the + is their mean. ' +
      'Blue line: the projection direction r (angle slider); dotted: projections of the centroids onto it. ' +
      'Gray dashed: the principal axis of Σ_inter.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 360, xlim: [-1.6, 4], ylim: [-1.4, 3], equal: true, xlabel: "x'₁", ylabel: "x'₂" });
  let mu = [[0, 0], [2.4, 0.6], [1.0, 1.6]];          // centroids of the slide
  mu.forEach((_, k) => plot.draggable(() => mu[k], (x, y) => { mu[k] = [x, y]; draw(); }));
  const ang = slider(ui.controls, 'angle of r (°)', { min: 0, max: 180, step: 0.5, value: 17 }, draw);
  function stats() {
    const m = la.mean(mu), S = la.cov(mu, m);         // Σ_inter = 1/K Σ (μ'_y - μ̄')(μ'_y - μ̄')^T
    const E = la.eigSym(S);
    return { m, S, E };
  }
  const deg = (v) => ((Math.atan2(v[1], v[0]) * 180 / Math.PI) % 180 + 180) % 180;
  button(ui.controls, 'Principal axis', () => { ang.set(+deg(stats().E.vectors[0]).toFixed(1)); draw(); });
  button(ui.controls, 'Poor direction (μ\'₂, μ\'₃ collide)', () => {
    const d = la.sub(mu[2], mu[1]); ang.set(+deg([-d[1], d[0]]).toFixed(1)); draw();
  });
  function draw() {
    const { m, S, E } = stats();
    const t = ang.get() * Math.PI / 180, r = [Math.cos(t), Math.sin(t)];
    plot.clear(); plot.axes();
    mu.forEach((c, k) => plot.ellipse(c, [[1, 0], [0, 1]], 1, { color: alpha(CLASS[k], .6), width: 1.5 }));
    const u = E.vectors[0];
    plot.line([la.sub(m, la.scale(u, 6)), la.add(m, la.scale(u, 6))], { color: C.gray, width: 1.5, dash: [6, 4] });
    plot.line([la.sub(m, la.scale(r, 6)), la.add(m, la.scale(r, 6))], { color: C.blue, width: 2.5 });
    const proj = mu.map((c) => la.dot(la.sub(c, m), r));
    mu.forEach((c, k) => {
      const p = la.add(m, la.scale(r, proj[k]));
      plot.line([c, p], { color: C.gray, width: 1, dash: [2, 3] });
      plot.point(p[0], p[1], { color: CLASS[k], r: 4 });
    });
    mu.forEach((c, k) => plot.point(c[0], c[1], { color: CLASS[k], r: 6, label: `μ'${'₁₂₃'[k]}` }));
    plot.point(m[0], m[1], { shape: '+', color: C.black, r: 5 });
    const spread = la.dot(r, la.matvec(S, r));
    const gaps = [Math.abs(proj[0] - proj[1]), Math.abs(proj[0] - proj[2]), Math.abs(proj[1] - proj[2])];
    ui.readout.textContent = `spread rᵀΣ_inter r = ${fmt(spread)}   (eigenvalues of Σ_inter: λ₁ = ${fmt(E.values[0])}, λ₂ = ${fmt(E.values[1])})` +
      `   smallest gap between projected centroids: ${fmt(Math.min(...gaps))}`;
  }
  draw();
}
