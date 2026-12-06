// Infinitely many features of the Gaussian kernel (Geek Break "Infinitely many features (1/4)-(3/4)"):
// k(x, x') = Σ_n φ_n(x) φ_n(x') with φ_n(x) = e^(−x²/σ²) √((2/σ²)^n / n!) xⁿ; truncation after N features.
export function mount(el, PR) {
  const { C, Plot, layout, slider, legend, fmt } = PR;
  const ui = layout(el, {
    title: 'The Gaussian kernel as an inner product of infinitely long feature vectors',
    caption: 'Black: the kernel k(x, x\') = e^(−(x − x\')²/σ²) as a function of x\'. Orange: the inner product of the first N features ' +
      'Σ_{n<N} φ_n(x) φ_n(x\'). Right: the feature values φ_n(x) of the chosen x. No finite N is exact everywhere.',
  });
  const P = new Plot(ui.stage, { width: 380, height: 300, xlim: [-3, 3], ylim: [-0.4, 1.3], xlabel: 'x\'', ylabel: 'k(x, x\')' });
  const F = new Plot(ui.stage, { width: 260, height: 300, xlim: [-0.6, 12.6], ylim: [-1.2, 1.2], xlabel: 'n', ylabel: 'φ_n(x)' });
  legend(ui.stage, [[C.black, 'kernel', '-'], [C.orange, 'first N features', '-']]);
  const xs = slider(ui.controls, 'x', { min: -2, max: 2, step: 0.05, value: 1 }, draw);
  const sg = slider(ui.controls, 'σ', { min: 0.5, max: 2, step: 0.05, value: 1 }, draw);
  const Ns = slider(ui.controls, 'N features', { min: 1, max: 13, step: 1, value: 4, format: (v) => v.toFixed(0) }, draw);
  const fact = [1]; for (let n = 1; n < 40; n++) fact[n] = fact[n - 1] * n;
  const phi = (n, x, s2) => Math.exp(-x * x / s2) * Math.sqrt((2 / s2) ** n / fact[n]) * x ** n;
  function draw() {
    const x = xs.get(), s2 = sg.get() ** 2, N = Ns.get();
    const kN = (t) => { let s = 0; for (let n = 0; n < N; n++) s += phi(n, x, s2) * phi(n, t, s2); return s; };
    const k = (t) => Math.exp(-((x - t) ** 2) / s2);
    P.clear().axes({ origin: true });
    P.fn(k, { color: C.black, width: 3 });
    P.fn(kN, { color: C.orange, width: 2 });
    P.line([[x, -0.4], [x, 1.3]], { color: C.gray, width: 1, dash: [3, 3] });
    let err = 0, at = 0;
    for (let t = -3; t <= 3.0001; t += 0.01) { const e = Math.abs(kN(t) - k(t)); if (e > err) { err = e; at = t; } }
    const vals = Array.from({ length: 13 }, (_, n) => phi(n, x, s2)), mx = Math.max(0.3, ...vals.map(Math.abs)) * 1.1;
    F.setLimits([-0.6, 12.6], [-mx, mx]);
    F.clear().axes({ origin: true, xticks: [0, 2, 4, 6, 8, 10, 12] });
    vals.forEach((v, n) => { const c = n < N ? C.orange : C.lightgray; F.line([[n - 0.35, 0], [n + 0.35, 0], [n + 0.35, v], [n - 0.35, v]], { color: c, width: 0, fill: c }); });
    ui.readout.textContent = `x = ${fmt(x)}, σ = ${fmt(sg.get())}, N = ${N}:  largest error on x' ∈ [−3, 3] is ${fmt(err)} (at x' = ${fmt(at, 2)})`;
  }
  draw();
}
