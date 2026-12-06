// The RKHS norm (slide "Reproducing Kernel Hilbert Spaces (RKHS)" and Geek Break "Reproducing kernels (1/3)-(3/3)"):
// f = Σ β_i k(x_i, ·) through given values (β = K⁻¹y), ‖f‖²_A = βᵀKβ, and f(x) = ⟨f, k(x, ·)⟩.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, la } = PR;
  const ui = layout(el, {
    title: 'Smoothness has a number: the RKHS norm ‖f‖²_A = βᵀKβ',
    caption: 'Drag the samples (dots): x_i horizontally, the required value f(x_i) vertically. Thick blue: the function with the ' +
      'smallest norm through these values, f = Σ β_i k(x_i, ·) with β = K⁻¹y; gray dashed: its bumps β_i k(x_i, ·); orange dotted: ' +
      'the bump k(x₀, ·) at the test point x₀, whose inner product with f reads off f(x₀).',
  });
  const P = new Plot(ui.stage, { width: 460, height: 320, xlim: [-3.5, 3.5], ylim: [-2.5, 2.5], xlabel: 'x', ylabel: 'f(x)' });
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
  function draw() {
    const l2 = 2 * ell.get() ** 2, k = (a, b) => Math.exp(-((a - b) ** 2) / l2);
    const xs = S.map((p) => p[0]), y = S.map((p) => p[1]);
    const K = xs.map((a) => xs.map((b) => k(a, b)));
    let beta;
    try { beta = la.solve(K.map((r, i) => r.map((v, j) => v + (i === j ? 1e-9 : 0))), y); } catch (e) { beta = y.map(() => 0); }
    const f = (x) => xs.reduce((s, xi, i) => s + beta[i] * k(xi, x), 0);
    const norm2 = la.dot(beta, la.matvec(K, beta)), t = x0.get();
    const yr = Math.min(12, Math.max(2.5, ...y.map(Math.abs), ...beta.map(Math.abs)) * 1.1);
    P.setLimits([-3.5, 3.5], [-yr, yr]);
    P.clear().axes({ origin: true });
    xs.forEach((xi, i) => P.fn((x) => beta[i] * k(xi, x), { color: C.gray, width: 1, dash: [4, 3] }));
    P.fn((x) => k(t, x), { color: C.orange, width: 1.5, dash: [2, 3] });
    P.fn(f, { color: C.base, width: 3 });
    S.forEach((p) => P.point(p[0], p[1], { color: C.base }));
    P.point(t, f(t), { color: C.blue, shape: 's', r: 4, label: `f(x₀) = ${fmt(f(t))}` });
    const terms = xs.map((xi, i) => `${fmt(beta[i])}·${fmt(k(xi, t))}`).join(' + ');
    ui.readout.innerHTML = `β = (${beta.map((v) => fmt(v, 4)).join(', ')}),  ‖f‖²_A = βᵀKβ = ${fmt(norm2, 4)}<br>` +
      `⟨f, k(x₀, ·)⟩ = Σ β_i k(x_i, x₀) = ${terms} = ${fmt(f(t))} = f(x₀)`;
  }
  draw();
}
