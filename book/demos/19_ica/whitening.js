// Whitening and the ICA pipeline (slides "First Approach: Decorrelation", "Whitening Transform", "Illustration of
// ICA", "ICA Pipeline: Degrees of Freedom"): uniform sources, A = [[2, 3], [2, 1]], Σ = A Aᵀ = U D Uᵀ,
// x̃ = D^(-1/2) Uᵀ x. Any extra rotation R keeps the covariance I -- only one angle is left for ICA.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, rng, la, fmt, alpha, column, bars, trace } = PR;
  const ui = layout(el, {
    title: 'From sources to whitened data: x̃ = D^(-1/2) Uᵀ A s',
    caption: 'Dots: 600 samples of two independent uniform sources (unit variance). Blue arrows: the images of the two ' +
      'source axes, i.e. the columns of the current mixing matrix. Black ellipse: the covariance (1σ). Step through the ' +
      'pipeline; in step 5 a rotation R is applied to the whitened data. Right, top: the sample covariance of the current ' +
      'data (variances and covariance). Right, bottom: the kurtosis of the 1st component of R x̃ for every angle φ -- the ' +
      'covariance cannot see R, the kurtosis can (dot: the current φ in step 5).',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 380, xlim: [-9, 9], ylim: [-6, 6], equal: true, xlabel: '1st component', ylabel: '2nd component' });
  const col = column(ui.stage);
  const cov = bars(col, { width: 300, height: 180, ylabel: 'sample covariance' });
  const kt = trace(col, { width: 300, height: 180, xlabel: 'φ [°]', ylabel: 'kurt of 1st component' });
  const stage = select(ui.controls, 'step', [['s', '1. sources s'], ['x', '2. mixtures x = A s'], ['u', '3. rotate: Uᵀ x'],
    ['w', '4. scale: x̃ = D^(-1/2) Uᵀ x'], ['r', '5. extra rotation: R x̃'], ['ica', '6. undo the rotation: ŝ = Ãᵀ x̃']], 'x', draw); stage.set('x');
  const phi = slider(ui.controls, 'R: angle φ', { min: -180, max: 180, step: 1, value: 30, format: (v) => v + '°' }, draw);
  const r = rng(3), s3 = Math.sqrt(3);
  const S = Array.from({ length: 600 }, () => [r.uniform(-s3, s3), r.uniform(-s3, s3)]);
  const A = [[2, 3], [2, 1]], Sig = la.matmul(A, la.T(A));          // [[13, 7], [7, 5]]
  const eig = la.eigSym(Sig);
  // ascending eigenvalues 0.938, 17.06 and the sign convention of the slide (numpy): Ã is a rotation by -138.6°
  const values = [eig.values[1], eig.values[0]], UT = [eig.vectors[1].map((v) => -v), eig.vectors[0].map((v) => -v)];
  const Dm = values.map((v) => 1 / Math.sqrt(v));
  const W = UT.map((u, k) => u.map((v) => v * Dm[k]));             // D^(-1/2) Uᵀ
  const At = la.matmul(W, A);                                       // orthogonal Ã
  const rot = (deg) => { const c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180); return [[c, -s], [s, c]]; };
  const angA = Math.atan2(At[1][0], At[0][0]) * 180 / Math.PI;
  const kurt1 = (Mx) => { let m2 = 0, m4 = 0; for (const p of S) { const y = Mx[0][0] * p[0] + Mx[0][1] * p[1]; m2 += y * y; m4 += y ** 4; } m2 /= S.length; return m4 / S.length / (m2 * m2) - 3; };
  const kcurve = Array.from({ length: 73 }, (_, i) => -180 + 5 * i).map((d) => [d, kurt1(la.matmul(rot(d), At))]);
  function draw() {
    const st = stage.get();
    let M = la.eye(2);                                              // current overall matrix applied to s
    if (st === 'x') M = A; else if (st === 'u') M = la.matmul(UT, A); else if (st === 'w') M = At;
    else if (st === 'r') M = la.matmul(rot(phi.get()), At); else if (st === 'ica') M = la.matmul(la.T(At), At);
    const big = st === 'x' || st === 'u';
    plot.setLimits(big ? [-9, 9] : [-3.2, 3.2], big ? [-6, 6] : [-2.6, 2.6], true);
    plot.clear().axes({ origin: true });
    const X = S.map((p) => la.matvec(M, p));
    for (const p of X) plot.point(p[0], p[1], { r: 2, color: alpha(C.base, .55) });
    const Cov = la.cov(X);
    plot.ellipse([0, 0], Cov, 1, { color: C.black, width: 1.5 });
    const col = (k) => [M[0][k], M[1][k]];
    plot.arrow([0, 0], col(0), { color: C.blue, label: 'source axis 1' });
    plot.arrow([0, 0], col(1), { color: C.blue, label: 'source axis 2' });
    // covariance entries of the current data (negative covariances are shown as a value only)
    cov.update([{ label: 'var 1st', value: Cov[0][0], color: C.base }, { label: 'var 2nd', value: Cov[1][1], color: C.base },
      { label: 'covariance', value: Cov[0][1], color: Math.abs(Cov[0][1]) > 0.05 ? C.red : C.green }]);
    // kurtosis of the 1st component of R x̃ over φ; dot at the current φ in step 5
    kt.update([{ points: kcurve, color: C.blue }], { mark: st === 'r' ? phi.get() : null, xlim: [-180, 180], ylim: [-1.4, 0.2] });
    kt.plot.line([[-180, -1.2], [180, -1.2]], { color: C.gray, width: 1, dash: [4, 3] });
    if (st === 'r') { const kv = kurt1(M); kt.plot.point(phi.get(), kv, { color: C.orange, r: 4 }); kt.plot.tag(175, 0.15, `kurt = ${fmt(kv, 3)}`, { align: 'right', baseline: 'top', size: 10, color: C.orange }); }
    const msg = {
      s: 'independent unit-variance sources: covariance I',
      x: `Σ = A Aᵀ = [[13, 7], [7, 5]], eigenvalues ${fmt(values[0], 3)} and ${fmt(values[1], 4)}; 4 unknowns`,
      u: 'eigenvector basis: uncorrelated, but different variances',
      w: `white (covariance I); Ã is a rotation by ${fmt(angA, 4)}°: 1 unknown left`,
      r: 'still white: the covariance cannot see R, the kurtosis can',
      ica: 'the square is axis-aligned again: the sources are recovered',
    };
    ui.readout.textContent = msg[st];
  }
  draw();
}
