// Infinitely many features of the Gaussian kernel (Geek Break "Infinitely many features (1/4)-(3/4)"):
// k(x, x') = Σ_n φ_n(x) φ_n(x') with φ_n(x) = e^(−x²/σ²) √((2/σ²)^n / n!) xⁿ; truncation after N features.
export function mount(el, PR) {
  const { C, Plot, layout, slider, legend, fmt, trace, column } = PR;
  const ui = layout(el, {
    title: 'The Gaussian kernel as an inner product of infinitely long feature vectors',
    caption: 'Black: the kernel k(x, x\') = e^(−(x − x\')²/σ²) as a function of x\'. Orange: the inner product of the first N features ' +
      'Σ_{n<N} φ_n(x) φ_n(x\'); red: the largest error. Right, top: the feature values φ_n(x) of the chosen x (orange: used). ' +
      'Right, bottom: the largest error on x\' ∈ [−3, 3] for every N (log scale); dashed: the current N. No finite N is exact everywhere.',
  });
  const left = column(ui.stage);
  const P = new Plot(left, { width: 400, height: 320, xlim: [-3, 3], ylim: [-0.4, 1.45], xlabel: 'x\'', ylabel: 'k(x, x\')' });
  legend(left, [[C.black, 'kernel', '-'], [C.orange, 'first N features', '-']]);
  const col = column(ui.stage);
  const F = new Plot(col, { width: 300, height: 160, xlim: [-0.6, 12.6], ylim: [-1.2, 1.2], xlabel: 'n', ylabel: 'φ_n(x)' });
  const tr = trace(col, { width: 300, height: 160, xlabel: 'N features', ylabel: 'largest error', log: true });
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
    P.line([[x, -0.4], [x, 1.45]], { color: C.gray, width: 1, dash: [3, 3] });
    // largest error on [−3, 3] for every N = 1 … 13 (partial sums), the current N marked
    const ts = [];
    for (let t = -3; t <= 3.0001; t += 0.01) ts.push(t);
    const ph = Array.from({ length: 13 }, (_, n) => phi(n, x, s2));
    const errN = [], sums = ts.map(() => 0);
    let err = 0, at = 0;
    for (let n = 0; n < 13; n++) {
      let e = 0, a = 0;
      ts.forEach((t, j) => { sums[j] += ph[n] * phi(n, t, s2); const d = Math.abs(sums[j] - k(t)); if (d > e) { e = d; a = t; } });
      errN.push([n + 1, Math.max(e, 1e-12)]);
      if (n + 1 === N) { err = e; at = a; }
    }
    P.line([[at, k(at)], [at, kN(at)]], { color: C.red, width: 3 });
    P.tag(P.xlim[0], P.ylim[1], `N = ${N}: largest error ${fmt(err, 2)} at x' = ${fmt(at, 2)}`, { baseline: 'top', size: 11, color: C.red });
    const vals = ph, mx = Math.max(0.3, ...vals.map(Math.abs)) * 1.1;
    F.setLimits([-0.6, 12.6], [-mx, mx]);
    F.clear().axes({ origin: true, xticks: [0, 2, 4, 6, 8, 10, 12] });
    vals.forEach((v, n) => { const c = n < N ? C.orange : C.lightgray; F.line([[n - 0.35, 0], [n + 0.35, 0], [n + 0.35, v], [n - 0.35, v]], { color: c, width: 0, fill: c }); });
    tr.update([{ points: errN, color: C.red }], { mark: N, xlim: [0.5, 13.5] });
    tr.plot.point(N, Math.log10(Math.max(err, 1e-12)), { color: C.red, r: 4 });
    ui.readout.textContent = '';
  }
  draw();
}
