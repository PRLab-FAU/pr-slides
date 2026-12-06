// Covariance vs. precision matrix for the dependency ladder (slides "Naive Bayes (cont.)": first-order dependency,
// tridiagonal precision matrix, sigma_ij = rho^|i-j| for a stationary chain, order of the features matters).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, rng, la, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Σ is dense, Σ⁻¹ shows the dependency structure',
    caption: 'Left: covariance matrix Σ, right: precision matrix Λ = Σ⁻¹ (d = 8). Blue: positive, orange: negative ' +
      'entries, white: exactly zero; the darker, the larger the magnitude. Permuting the features reorders rows and ' +
      'columns -- the first-order chain is then no longer visible as a band. The titles count the non-zero entries.',
  });
  const d = 8, opts = { width: 300, height: 300, xlim: [0, d], ylim: [0, d], equal: true, margin: 22 };
  const PS = new Plot(ui.stage, opts), PL = new Plot(ui.stage, opts);
  const model = select(ui.controls, 'model', [['indep', 'mutually independent'], ['chain', 'first-order chain'], ['full', 'full dependency']], 'chain', update);
  const rho = slider(ui.controls, 'ρ (chain)', { min: -0.9, max: 0.9, step: 0.05, value: 0.6 }, update);
  let perm = [...Array(d).keys()], seed = 3;
  button(ui.controls, 'Permute features', () => { perm = rng(++seed).shuffle([...Array(d).keys()]); update(); });
  button(ui.controls, 'Original order', () => { perm = [...Array(d).keys()]; update(); });
  let S, Lam;
  function update() {
    const r = rho.get(), g = rng(11);
    let B;
    if (model.get() === 'chain') B = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => Math.pow(r, Math.abs(i - j))));
    else if (model.get() === 'indep') B = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => (i === j ? 0.5 + 1.5 * ((i * 7) % 5) / 4 : 0)));
    else { const A = Array.from({ length: d }, () => Array.from({ length: d }, () => g.normal())); B = la.matmul(A, la.T(A)); for (let i = 0; i < d; i++) B[i][i] += 0.5; }
    S = perm.map((i) => perm.map((j) => B[i][j]));
    Lam = la.inv(S);
    for (const M of [S, Lam]) for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) if (Math.abs(M[i][j]) < 1e-9) M[i][j] = 0;
    draw();
  }
  function heat(P, M, title) {
    const mx = Math.max(...M.flat().map(Math.abs));
    P.clear();
    P.field((x, y) => {
      const i = d - 1 - Math.floor(y), j = Math.floor(x);
      if (i < 0 || j < 0 || i >= d || j >= d) return null;
      const v = M[i][j];
      return v === 0 ? '#ffffff' : alpha(v > 0 ? C.base : C.orange, 0.15 + 0.85 * Math.abs(v) / mx);
    }, 3);
    for (let k = 0; k <= d; k++) { P.line([[k, 0], [k, d]], { color: C.lightgray, width: 1 }); P.line([[0, k], [d, k]], { color: C.lightgray, width: 1 }); }
    for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) if (M[i][j] !== 0) P.text(j + 0.5, d - i - 0.5, fmt(M[i][j], 2), { size: 9, align: 'center' });
    for (let i = 0; i < d; i++) P.text(-0.05, d - i - 0.5, `${perm[i] + 1}`, { size: 9, align: 'right', color: C.gray });
    P.text(0, d + 0.02, title, { size: 12, baseline: 'bottom' });
  }
  function draw() {
    const nz = (M) => M.flat().filter((v) => v !== 0).length;
    let band = true;
    for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) if (Math.abs(i - j) > 1 && Lam[i][j] !== 0) band = false;
    heat(PS, S, `Σ: ${nz(S)} of ${d * d} non-zero`);
    heat(PL, Lam, `Λ = Σ⁻¹: ${nz(Lam)} non-zero, ${band ? 'tridiagonal' : 'not tridiagonal'}`);
    ui.readout.textContent = `feature order: ${perm.map((i) => i + 1).join(' ')}`;
  }
  update();
}
