// The RKHS norm (slide "Reproducing Kernel Hilbert Spaces (RKHS)" and Geek Break "Reproducing kernels (1/3)-(3/3)"):
// f = Σ β_i k(x_i, ·) through given values (β = K⁻¹y), ‖f‖²_A = βᵀKβ, and f(x) = ⟨f, k(x, ·)⟩.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, la, trace, column } = PR;
  const ui = layout(el, {
    title: 'Smoothness has a number: the RKHS norm ‖f‖²_A = βᵀKβ',
    caption: 'Drag the samples (dots): x_i horizontally, the required value f(x_i) vertically. Thick blue: the function with the ' +
      'smallest norm through these values, f = Σ β_i k(x_i, ·) with β = K⁻¹y; gray dashed: its bumps β_i k(x_i, ·); orange dotted: ' +
      'the bump k(x₀, ·) at the test point x₀, whose inner product with f reads off f(x₀). Right: the coefficients β_i, and ' +
      'the norm ‖f‖²_A of the interpolant for every kernel width ℓ (log scale; dashed: the current ℓ).',
  });
  const P = new Plot(ui.stage, { width: 440, height: 320, xlim: [-3.5, 3.5], ylim: [-2.5, 2.5], xlabel: 'x', ylabel: 'f(x)' });
  const col = column(ui.stage);
  const Bp = new Plot(col, { width: 300, height: 150, xlim: [0.4, 4.6], ylim: [-1, 1], ylabel: 'β_i' });
  const tr = trace(col, { width: 300, height: 160, xlabel: 'kernel width ℓ', ylabel: '‖f‖²_A', log: true });
  const PRESETS = {
    smooth: [[-1.5, 1], [-0.5, 1], [0.5, 1], [1.5, 1]],
    wiggly: [[-1.5, 1], [-0.5, -1], [0.5, 1], [1.5, -1]],
    repro: [[-1, 1 - 0.5 * Math.exp(-3.125)], [1.5, Math.exp(-3.125) - 0.5]],   // f = k(−1, ·) − 0.5 k(1.5, ·)
  };
  let S = PRESETS.smooth.map((p) => [...p]);
  for (let i = 0; i < 4; i++) P.draggable(() => (S[i] ? S[i] : [-99, -99]), (u, v) => { if (S[i]) { S[i] = [u, v]; draw(); } });
  const pre = select(ui.controls, 'values', [['smooth', '(1, 1, 1, 1)'], ['wiggly', '(1, −1, 1, −1)'], ['repro', 'f = k(−1, ·) − 0.5 k(1.5, ·)']], 'smooth',
    (v) => { S = PRESETS[v].map((p) => [...p]); if (v === 'repro') x0.set(0); draw(); });
  pre.set('smooth');
  const ell = slider(ui.controls, 'kernel width ℓ', { min: 0.3, max: 2, step: 0.05, value: 1 }, draw);
  const x0 = slider(ui.controls, 'test point x₀', { min: -3, max: 3, step: 0.05, value: 0 }, draw);
  // β = K⁻¹y and ‖f‖² = βᵀKβ for the kernel width l
  function interp(l) {
    const l2 = 2 * l * l, k = (a, b) => Math.exp(-((a - b) ** 2) / l2);
    const xs = S.map((p) => p[0]), y = S.map((p) => p[1]);
    const K = xs.map((a) => xs.map((b) => k(a, b)));
    let beta;
    try { beta = la.solve(K.map((r, i) => r.map((v, j) => v + (i === j ? 1e-9 : 0))), y); } catch (e) { beta = y.map(() => 0); }
    if (beta.some((v) => !isFinite(v))) beta = y.map(() => 0);
    return { k, xs, y, beta, norm2: la.dot(beta, la.matvec(K, beta)) };
  }
  function draw() {
    const { k, xs, y, beta, norm2 } = interp(ell.get()), t = x0.get();
    const f = (x) => xs.reduce((s, xi, i) => s + beta[i] * k(xi, x), 0);
    const yr = Math.min(12, Math.max(2.5, ...y.map(Math.abs), ...beta.map(Math.abs)) * 1.1);
    P.setLimits([-3.5, 3.5], [-yr, yr * 1.15]);
    P.clear().axes({ origin: true });
    xs.forEach((xi, i) => P.fn((x) => beta[i] * k(xi, x), { color: C.gray, width: 1, dash: [4, 3] }));
    P.fn((x) => k(t, x), { color: C.orange, width: 1.5, dash: [2, 3] });
    P.fn(f, { color: C.base, width: 3 });
    S.forEach((p) => P.point(p[0], p[1], { color: C.base }));
    P.point(t, f(t), { color: C.blue, shape: 's', r: 4, label: `f(x₀) = ${fmt(f(t))}` });
    P.tag(P.xlim[0], P.ylim[1], `‖f‖²_A = βᵀKβ = ${fmt(norm2, 3)}`, { baseline: 'top', size: 12 });
    // coefficients β_i (signed bars)
    const m = beta.length, bm = Math.max(0.5, ...beta.map(Math.abs)) * 1.3;
    Bp.setLimits([0.4, m + 0.6], [-bm, bm]);
    Bp.clear().axes({ xticks: beta.map((_, i) => i + 1) });
    Bp.line([[0.4, 0], [m + 0.6, 0]], { color: C.gray, width: 1 });
    beta.forEach((v, i) => {
      const c = v >= 0 ? C.base : C.orange;
      Bp.line([[i + 0.7, 0], [i + 1.3, 0], [i + 1.3, v], [i + 0.7, v]], { color: c, width: 0, fill: c });
      Bp.text(i + 1, v + (v >= 0 ? 1 : -1) * bm * 0.05, fmt(v, 3), { align: 'center', baseline: v >= 0 ? 'bottom' : 'top', size: 10 });
    });
    // norm over the kernel width
    const pts = [];
    for (let l = 0.3; l <= 2.0001; l += 0.05) pts.push([l, Math.max(interp(l).norm2, 1e-6)]);
    tr.update([{ points: pts, color: C.base }], { mark: ell.get(), xlim: [0.3, 2] });
    tr.plot.point(ell.get(), Math.log10(Math.max(norm2, 1e-6)), { color: C.base, r: 4 });
    const terms = xs.map((xi, i) => beta[i] * k(xi, t)).map((v, i) => (i ? (v < 0 ? ' − ' : ' + ') + fmt(Math.abs(v)) : fmt(v))).join('');
    ui.readout.textContent = `⟨f, k(x₀, ·)⟩ = Σ β_i k(x_i, x₀) = ${terms}` + (m > 2 ? '' : ` = ${fmt(f(t))}`) + ' = f(x₀)';
  }
  draw();
}
