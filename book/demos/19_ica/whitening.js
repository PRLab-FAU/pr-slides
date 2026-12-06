// Whitening and the ICA pipeline (slides "First Approach: Decorrelation", "Whitening Transform", "Illustration of
// ICA", "ICA Pipeline: Degrees of Freedom"): uniform sources, A = [[2, 3], [2, 1]], Σ = A Aᵀ = U D Uᵀ,
// x̃ = D^(-1/2) Uᵀ x. Any extra rotation R keeps the covariance I -- only one angle is left for ICA.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, rng, la, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'From sources to whitened data: x̃ = D^(-1/2) Uᵀ A s',
    caption: 'Dots: 600 samples of two independent uniform sources (unit variance). Blue arrows: the images of the two ' +
      'source axes, i.e. the columns of the current mixing matrix. Black ellipse: the covariance (1σ). Step through the ' +
      'pipeline; in the last step a rotation R is applied to the whitened data.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 380, xlim: [-9, 9], ylim: [-6, 6], equal: true, xlabel: '1st component', ylabel: '2nd component' });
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
    const names = { s: 's', x: 'x = A s', u: 'Uᵀ x', w: 'x̃ = Ã s', r: 'R x̃', ica: 'ŝ = Ãᵀ x̃' };
    let txt = `${names[st]}: sample covariance [[${fmt(Cov[0][0])}, ${fmt(Cov[0][1])}], [${fmt(Cov[1][0])}, ${fmt(Cov[1][1])}]]`;
    if (st === 'x') txt += `  --  Σ = A Aᵀ = [[13, 7], [7, 5]], eigenvalues ${fmt(values[0], 3)} and ${fmt(values[1], 4)}; n² = 4 unknowns in A`;
    if (st === 'u') txt += '  --  rotated into the eigenvector basis: uncorrelated, but different variances';
    if (st === 'w') txt += `  --  white (covariance I); Ã is a rotation by ${fmt(angA, 4)}°: n(n-1)/2 = 1 unknown left`;
    if (st === 'r') txt += '  --  still white: second-order statistics cannot tell R x̃ from x̃, only the tilted square can';
    if (st === 'ica') txt += '  --  the square is axis-aligned again: the sources are recovered';
    ui.readout.textContent = txt;
  }
  draw();
}
