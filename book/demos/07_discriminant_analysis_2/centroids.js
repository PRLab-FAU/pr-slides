// Rank-reduced LDA (slides "Rank Reduced Linear Discriminant Analysis", "Keeping the Centroids Apart"):
// K = 3 sphered class centroids (shared covariance I), a projection line with direction r; the spread of the
// projected centroids is r^T Σ_inter r, largest along the principal axis of Σ_inter.
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, button, la, fmt, alpha, trace, column } = PR;
  const ui = layout(el, {
    title: 'Keeping the centroids apart: PCA of the sphered class means',
    caption: 'Sphered space: every class has covariance I (circles: 1σ). Drag the centroids μ\'₁, μ\'₂, μ\'₃; the + is their mean. ' +
      'Blue line: the projection direction r (angle slider); dotted: projections of the centroids onto it. ' +
      'Gray dashed: the principal axis of Σ_inter. Upper right: the spread rᵀΣ_inter r for every angle (dashed: λ₁, λ₂), the dot is ' +
      'the current r. Lower right: the projected centroids on the line r and their smallest gap.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 350, xlim: [-1.6, 4], ylim: [-1.4, 3], equal: true, xlabel: "x'₁", ylabel: "x'₂" });
  const col = column(ui.stage);
  const sp = trace(col, { width: 310, height: 190, xlabel: 'angle of r (°)', ylabel: 'rᵀΣ_inter r' });
  const line = new Plot(col, { width: 310, height: 130, xlim: [-3, 3], ylim: [-0.8, 2.4], xlabel: 'rᵀ(μ\'_y − μ̄\')' });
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
    // spread over all directions; the eigenvalues are its maximum and minimum
    const curve = [];
    for (let p = 0; p <= 180; p += 1) { const q = p * Math.PI / 180, v = [Math.cos(q), Math.sin(q)]; curve.push([p, la.dot(v, la.matvec(S, v))]); }
    const top = Math.max(E.values[0], 1e-3) * 1.35;
    sp.update([{ points: [[0, E.values[0]], [180, E.values[0]]], color: C.orange, dash: [4, 3] },
      { points: [[0, E.values[1]], [180, E.values[1]]], color: C.green, dash: [4, 3] },
      { points: curve, color: C.blue }], { mark: ang.get(), xlim: [0, 180], ylim: [0, top] });
    sp.plot.point(ang.get(), spread, { color: C.red, r: 5 });
    sp.plot.tag(180, top, `rᵀΣr = ${fmt(spread)}`, { align: 'right', baseline: 'top', color: C.red });
    sp.plot.tag(0, top, `λ₁ = ${fmt(E.values[0])}, λ₂ = ${fmt(E.values[1])}`, { baseline: 'top', color: C.gray, size: 10 });
    // the 1-D result: the projected centroids on r
    const R = Math.max(1, ...mu.map((c) => Math.hypot(...la.sub(c, m)))) * 1.1;
    line.setLimits([-R, R], [-0.8, 2.4]); line.clear().axes({ yticks: [], grid: false });
    line.line([[-R, 0], [R, 0]], { color: C.blue, width: 2 });
    proj.forEach((p, k) => line.point(p, 0, { color: CLASS[k], r: 6, label: `μ'${'₁₂₃'[k]}` }));
    const g = Math.min(...gaps);
    line.tag(-R, 2.4, `smallest gap ${fmt(g)}`, { baseline: 'top', color: g < 0.15 ? C.red : C.black });
    ui.readout.textContent = '';
  }
  draw();
}
