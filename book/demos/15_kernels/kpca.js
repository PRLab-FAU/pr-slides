// Kernel PCA (slides "Kernel PCA" ... "Kernel PCA: Example"): the slide's two rings (m = 60), linear PCA vs. kernel PCA
// with the Gaussian kernel; eigenvectors of the centered kernel matrix K̃ = HKH, projection c = Σ_k α_ik k̃(x, x_k).
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, fmt, la, bars } = PR;
  const ui = layout(el, {
    title: 'Kernel PCA on two rings',
    caption: 'Blue dots: inner ring, orange squares: outer ring (the colours are for display only, PCA does not use them). ' +
      'Top right: projections on the first two kernel principal components, with the ranges of both rings on the first one. ' +
      'Bottom left: projections on the first linear principal component (two rows only for visibility). Bottom right: the ' +
      'largest eigenvalues λ_i = μ_i/m of the kernel matrix. Drag the black cross in the left plot: its projections are marked.',
  });
  const D = new Plot(ui.stage, { width: 340, height: 300, xlim: [-3.6, 3.6], ylim: [-3.6, 3.6], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const Kp = new Plot(ui.stage, { width: 340, height: 300, xlim: [-0.8, 0.8], ylim: [-0.8, 0.8], xlabel: '1st kernel PC', ylabel: '2nd' });
  const Lp = new Plot(ui.stage, { width: 340, height: 170, xlim: [-3.6, 3.6], ylim: [-1.6, 2], xlabel: '1st PC' });
  const eb = bars(ui.stage, { width: 340, height: 170, ylabel: 'kernel PCA eigenvalue λ_i', format: (v) => fmt(v, 2) });
  const IN = [[-0.93, 0.23], [0.98, -0.01], [0.66, 1.12], [0.83, 0.03], [-0.29, 1.07], [-0.89, 0.78], [0.46, -0.52], [-0.85, 0.86], [-1.04, -0.04], [0.76, 0.43], [0.04, -0.74], [-1.13, 0.02], [-0.44, 1.14], [0.23, -0.55], [-0.34, 1.35], [-0.97, 0.60], [0.78, 1.15], [-0.76, 0.84], [0.25, 1.05], [-0.05, 1.28], [0.02, -0.63], [-0.19, 1.40], [-1.00, 0.40], [0.77, 0.21], [0.82, 0.11], [-0.16, -0.82], [-1.04, 0.02], [-0.13, 1.19], [0.55, 1.15], [1.07, 0.10]];
  const OUT = [[-3.03, -0.01], [2.36, 2.39], [-2.15, -1.83], [0.52, -2.64], [-2.22, -1.63], [2.76, -1.27], [2.60, 0.96], [-2.91, -0.23], [-2.89, 1.06], [2.60, 1.37], [-1.90, -2.06], [1.77, -2.02], [-2.59, -1.42], [-0.17, 3.28], [1.68, -2.32], [-3.16, 0.11], [-3.03, 0.09], [0.08, -2.57], [1.68, 2.52], [1.40, -2.65], [-1.19, -2.42], [0.69, -2.52], [1.11, 3.12], [0.98, -2.51], [1.15, 3.22], [2.64, 1.78], [1.87, -2.07], [1.88, -1.91], [2.21, -1.85], [-2.78, 0.80]];
  const X = [...IN, ...OUT], m = X.length, cls = X.map((_, i) => (i < 30 ? 1 : -1));
  let test = [1.8, 0.2];
  D.draggable(() => test, (u, v) => { test = [u, v]; draw(); });
  const s2 = slider(ui.controls, 'σ²', { min: 0.2, max: 10, step: 0.1, value: 2 }, draw);
  const cen = checkbox(ui.controls, 'center K̃ = HKH', true, draw);
  // linear PCA (fixed): covariance (1/m) Σ (x − μ)(x − μ)ᵀ
  const mu = la.mean(X), lin = la.eigSym(la.cov(X, mu)), e1 = lin.vectors[0];
  const proj = (x) => (x[0] - mu[0]) * e1[0] + (x[1] - mu[1]) * e1[1];
  function draw() {
    const g2 = s2.get(), k = (a, b) => Math.exp(-((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) / g2);
    const K = X.map((a) => X.map((b) => k(a, b)));
    const r = K.map((row) => row.reduce((s, v) => s + v, 0) / m), g = r.reduce((s, v) => s + v, 0) / m;
    const centered = cen.get();
    const Kc = centered ? K.map((row, i) => row.map((v, j) => v - r[i] - r[j] + g)) : K;
    const { values, vectors } = la.eigSym(Kc);
    // α_i = v_i / √μ_i so that the component e_i = Σ α_ik φ̃(x_k) has unit length; projection of x_l: √μ_i v_il
    const comps = [0, 1].map((c) => {
      let v = vectors[c]; const s = v.slice(0, 30).reduce((a, b) => a + b, 0) > 0 ? -1 : 1;  // sign: inner ring negative
      v = v.map((t) => t * s); const sq = Math.sqrt(Math.max(values[c], 1e-12));
      return { alpha: v.map((t) => t / sq), proj: v.map((t) => t * sq) };
    });
    const kt = X.map((b) => k(test, b)), mt = kt.reduce((s, v) => s + v, 0) / m;
    const ktc = centered ? kt.map((v, j) => v - mt - r[j] + g) : kt;
    const ct = comps.map((c) => c.alpha.reduce((s, a, j) => s + a * ktc[j], 0));
    D.clear().axes();
    X.forEach((p, i) => D.point(p[0], p[1], { color: cls[i] > 0 ? C.base : C.orange, shape: cls[i] > 0 ? 'o' : 's', r: 3.5 }));
    D.point(test[0], test[1], { color: C.black, shape: '+', r: 7 });
    Lp.clear().axes({ yticks: [] });
    X.forEach((p, i) => Lp.point(proj(p), cls[i] > 0 ? 0.6 : -0.6, { color: cls[i] > 0 ? C.base : C.orange, shape: cls[i] > 0 ? 'o' : 's', r: 3.5 }));
    Lp.point(proj(test), 0, { color: C.black, shape: '+', r: 7 });
    Lp.tag(Lp.xlim[0], Lp.ylim[1], `linear PCA: eigenvalues ${fmt(lin.values[1])}, ${fmt(lin.values[0])} -- rings mixed`, { baseline: 'top', size: 10 });
    const all = [...comps[0].proj, ...comps[1].proj, ...ct], lim = Math.max(0.3, ...all.map(Math.abs)) * 1.1;
    Kp.setLimits([-lim, lim], [-lim, lim * 1.5]);
    const st = lim > 1.5 ? 0.5 : lim > 0.6 ? 0.2 : 0.1, yt = [];
    for (let v = -Math.floor(lim / st) * st; v <= lim * 0.95; v += st) yt.push(+v.toFixed(6));
    Kp.clear().axes({ origin: true, yticks: yt });
    X.forEach((_, i) => Kp.point(comps[0].proj[i], comps[1].proj[i], { color: cls[i] > 0 ? C.base : C.orange, shape: cls[i] > 0 ? 'o' : 's', r: 3.5 }));
    Kp.point(ct[0], ct[1], { color: C.black, shape: '+', r: 7 });
    Kp.tag(ct[0], ct[1], ` c₁ = ${fmt(ct[0], 2)}`, { size: 10, baseline: 'bottom' });
    // ranges of the two rings on the first kernel component, drawn as bars above the samples
    const p1 = comps[0].proj, r1 = [Math.min(...p1.slice(0, 30)), Math.max(...p1.slice(0, 30))], r2 = [Math.min(...p1.slice(30)), Math.max(...p1.slice(30))];
    const sep = r1[1] < r2[0] || r2[1] < r1[0], yb = lim * 1.1;
    Kp.line([[r1[0], yb], [r1[1], yb]], { color: C.base, width: 5 });
    Kp.line([[r2[0], yb + lim * 0.1], [r2[1], yb + lim * 0.1]], { color: C.orange, width: 5 });
    Kp.tag(Kp.xlim[0], Kp.ylim[1], `inner [${fmt(r1[0], 2)}, ${fmt(r1[1], 2)}], outer [${fmt(r2[0], 2)}, ${fmt(r2[1], 2)}]`, { baseline: 'top', size: 10 });
    Kp.tag(Kp.xlim[1], Kp.ylim[0], sep ? 'separated' : 'overlap', { align: 'right', baseline: 'bottom', size: 11, color: sep ? C.darkgreen : C.red });
    eb.update(values.slice(0, 6).map((v, i) => ({ label: `λ${'₁₂₃₄₅₆'[i]}`, value: Math.max(v, 0) / m, color: i < 2 ? C.base : C.lightgray })));
    ui.readout.textContent = centered ? '' : 'K NOT centered: the first component only describes the mean';
  }
  draw();
}
