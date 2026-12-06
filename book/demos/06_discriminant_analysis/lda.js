// Linear discriminant analysis (slides "Linear Discriminant Analysis" (algorithm), "(cont.)" decision rule with
// sphered data, nearest neighbour for two classes, "only the projection onto the line between the centroids matters").
// 1. pooled covariance  2. Sigma = U D U^T  3. phi(x) = D^(-1/2) U^T x  4. mu'_y = phi(mu_y);
// y* = argmin_y 1/2 ||phi(x) - mu'_y||^2 - log p(y).
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, la, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'LDA: whiten with the pooled covariance, then nearest class mean',
    caption: 'Left: original space; right: sphered space φ(x) = D^(−1/2) Uᵀ x, where both classes have identity ' +
      'covariance (circles: 1σ). Blue dots: class 0, orange squares: class 1. Black: LDA boundary. The star x and its ' +
      'projection (red) onto the line between the transformed means: only this projection decides. Drag the means ' +
      '(left) and the star (either plot). Bottom: histograms of the projections φ(x)ᵀ(μ′₁ − μ′₀) of the samples; black: ' +
      'the threshold; red: the star -- its side of the threshold is the decision.',
  });
  const Lp = new Plot(ui.stage, { width: 340, height: 320, xlim: [-3.5, 3.5], ylim: [-3, 3], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const Rp = new Plot(ui.stage, { width: 340, height: 320, xlim: [-4.5, 4.5], ylim: [-4.5, 4.5], equal: true, xlabel: 'φ₁', ylabel: 'φ₂' });
  const Pp = new Plot(ui.stage, { width: 470, height: 190, xlim: [-5, 5], ylim: [0, 1], xlabel: 'φ(x)ᵀ(μ′₁ − μ′₀)', ylabel: 'count' });
  const pr = slider(ui.controls, 'prior p(y=0)', { min: 0.05, max: 0.95, step: 0.01, value: 0.5 }, draw);
  let seed = 21;
  button(ui.controls, 'New sample', () => { seed++; noise(); draw(); });
  let mu = [[-1.1, 0.3], [0.9, -0.5]], x = [0.3, 1.2], Z;
  const t = 35 * Math.PI / 180, Lc = [[Math.cos(t) * 1.4, -Math.sin(t) * 0.45], [Math.sin(t) * 1.4, Math.cos(t) * 0.45]];
  function noise() { const g = rng(seed); Z = [0, 1].map(() => Array.from({ length: 40 }, () => [g.normal(), g.normal()])); }
  let U, dv, mt;
  const phi = (p) => [la.dot(U[0], p) / Math.sqrt(dv[0]), la.dot(U[1], p) / Math.sqrt(dv[1])];
  const phiInv = (q) => { const a = q[0] * Math.sqrt(dv[0]), b = q[1] * Math.sqrt(dv[1]); return [U[0][0] * a + U[1][0] * b, U[0][1] * a + U[1][1] * b]; };
  mu.forEach((_, k) => Lp.draggable(() => mu[k], (u, v) => { mu[k] = [u, v]; draw(); }));
  Lp.draggable(() => x, (u, v) => { x = [u, v]; draw(); });
  Rp.draggable(() => phi(x), (u, v) => { x = phiInv([u, v]); draw(); });
  function draw() {
    const X = Z.map((zs, k) => zs.map(([a, b]) => [mu[k][0] + Lc[0][0] * a + Lc[0][1] * b, mu[k][1] + Lc[1][0] * a + Lc[1][1] * b]));
    // 1. ML estimate of the joint (pooled within-class) covariance
    const means = X.map((Xk) => la.mean(Xk)), S = [[0, 0], [0, 0]], m = X[0].length + X[1].length;
    X.forEach((Xk, k) => Xk.forEach((p) => { const d = la.sub(p, means[k]); for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) S[i][j] += d[i] * d[j] / m; }));
    // 2. Sigma = U D U^T, 3. phi, 4. transformed means
    ({ values: dv, vectors: U } = la.eigSym(S));
    mt = means.map(phi);
    const p = [pr.get(), 1 - pr.get()], a = la.sub(mt[1], mt[0]);
    const thr = 0.5 * (la.dot(mt[1], mt[1]) - la.dot(mt[0], mt[0])) + Math.log(p[0] / p[1]);
    const cls = (q) => (la.dot(q, a) > thr ? 1 : 0);                      // q in sphered space
    const w = [0, 1].map((i) => U[0][i] * a[0] / Math.sqrt(dv[0]) + U[1][i] * a[1] / Math.sqrt(dv[1]));   // boundary in x: w^T x = thr
    // left plot
    Lp.clear();
    Lp.field((u, v) => alpha(PR.CLASS[w[0] * u + w[1] * v > thr ? 1 : 0], 0.15), 5);
    Lp.axes({ grid: false });
    X.forEach((Xk, k) => Xk.forEach((q) => Lp.point(q[0], q[1], { color: PR.CLASS[k], shape: k ? 's' : 'o', r: 3 })));
    Lp.ellipse(means[0], S, 1, { color: C.blue, width: 1.5 }); Lp.ellipse(means[1], S, 1, { color: '#a64d0f', width: 1.5 });
    Lp.hyperplane(w, -thr, { color: C.black, width: 2.5 });
    means.forEach((q, k) => Lp.point(q[0], q[1], { color: C.black, shape: '+', r: 7, label: k ? 'μ₁' : 'μ₀' }));
    Lp.point(x[0], x[1], { color: C.black, shape: 'x', r: 6, label: 'x' });
    // right plot (sphered space), centred on the transformed means
    const cx = (mt[0][0] + mt[1][0]) / 2, cy = (mt[0][1] + mt[1][1]) / 2;
    Rp.setLimits([cx - 4.5, cx + 4.5], [cy - 4.5, cy + 4.5], true);
    Rp.clear();
    Rp.field((u, v) => alpha(PR.CLASS[cls([u, v])], 0.15), 5);
    Rp.axes({ grid: false });
    X.forEach((Xk, k) => Xk.forEach((q) => { const r = phi(q); Rp.point(r[0], r[1], { color: PR.CLASS[k], shape: k ? 's' : 'o', r: 3 }); }));
    const I = [[1, 0], [0, 1]];
    mt.forEach((q, k) => Rp.ellipse(q, I, 1, { color: k ? '#a64d0f' : C.blue, width: 1.5 }));
    const aa = la.dot(a, a), dirn = la.scale(a, 1 / Math.sqrt(aa));
    Rp.line([la.sub(mt[0], la.scale(dirn, 9)), la.add(mt[1], la.scale(dirn, 9))], { color: C.gray, width: 1.2 });
    Rp.hyperplane(a, -thr, { color: C.black, width: 2.5 });
    const xs = phi(x), proj = la.add(mt[0], la.scale(a, la.dot(la.sub(xs, mt[0]), a) / aa));
    Rp.line([xs, proj], { color: C.red, width: 1.5, dash: [4, 3] });
    Rp.point(proj[0], proj[1], { color: C.red, r: 5 });
    mt.forEach((q, k) => Rp.point(q[0], q[1], { color: C.black, shape: '+', r: 7, label: k ? 'μ′₁' : 'μ′₀' }));
    Rp.point(xs[0], xs[1], { color: C.black, shape: 'x', r: 6, label: 'φ(x)' });
    const y = cls(xs);
    // the one dimension that decides: projections onto μ′₁ − μ′₀, threshold, star
    const Zs = X.map((Xk) => Xk.map((q) => la.dot(phi(q), a))), zx = la.dot(xs, a);
    const all = [...Zs.flat(), zx, thr], lo = Math.min(...all), hi = Math.max(...all), pad = 0.08 * (hi - lo), bw = (hi - lo + 2 * pad) / 30;
    const hist = Zs.map((zs) => { const c = new Array(30).fill(0); zs.forEach((z) => c[Math.min(29, Math.floor((z - lo + pad) / bw))]++); return c; });
    const top = Math.max(...hist.flat()) * 1.45 + 1;
    Pp.setLimits([lo - pad, hi + pad], [0, top]);
    Pp.clear(); Pp.axes({ grid: false });
    hist.forEach((c, k) => c.forEach((n, i) => { if (!n) return; const x0 = lo - pad + i * bw; Pp.line([[x0, 0], [x0, n], [x0 + bw, n], [x0 + bw, 0]], { color: PR.CLASS[k], width: 1, fill: alpha(PR.CLASS[k], 0.35) }); }));
    Pp.line([[thr, 0], [thr, top]], { color: C.black, width: 2 });
    Pp.line([[zx, 0], [zx, top * 0.8]], { color: C.red, width: 2, dash: [4, 3] });
    Pp.point(zx, top * 0.8, { color: C.red, shape: 'x', r: 6 });
    const frac = (v) => (v - Pp.xlim[0]) / (Pp.xlim[1] - Pp.xlim[0]), off = 0.03 * (hi - lo);
    const tl = frac(thr) < 0.6, sl = frac(zx) < 0.6;
    Pp.tag(thr + (tl ? off : -off), top, `threshold ${fmt(thr)}`, { align: tl ? 'left' : 'right', baseline: 'top' });
    Pp.tag(zx + (sl ? off : -off), top * 0.8, `x: ${fmt(zx)} → class ${y}`, { align: sl ? 'left' : 'right', color: C.red });
    ui.readout.textContent = `Σ̂ = [${fmt(S[0][0])}, ${fmt(S[0][1])}; ${fmt(S[1][0])}, ${fmt(S[1][1])}],  d₁₁ = ${fmt(dv[0])}, d₂₂ = ${fmt(dv[1])}`;
  }
  noise(); draw();
}
