// Kernel = inner product in feature space (slides "Kernel Functions", "Kernel Functions (cont.)" with the example
// k(x, x') = (xᵀx')², φ(x) = (x₁², √2 x₁x₂, x₂²), and "Feature Transforms (cont.)": distances from inner products).
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt } = PR;
  const ui = layout(el, {
    title: 'Two roads to the same number: φ(x)ᵀφ(x\') = (xᵀx\')²',
    caption: 'Drag x (blue) and x\' (orange). Right: the three products φ_n(x) φ_n(x\') of the explicit features and their sum, ' +
      'which always equals the kernel value (xᵀx\')². The sliders count the features of the kernel (xᵀx\')^p in d dimensions.',
  });
  const P = new Plot(ui.stage, { width: 320, height: 300, xlim: [-3.5, 3.5], ylim: [-3.5, 3.5], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const B = new Plot(ui.stage, { width: 320, height: 300, xlim: [0, 5], ylim: [-10, 30], xlabel: '', ylabel: 'value' });
  let x = [1, 2], xp = [3, 1];
  P.draggable(() => x, (u, v) => { x = [u, v]; draw(); });
  P.draggable(() => xp, (u, v) => { xp = [u, v]; draw(); });
  const phi = (v) => [v[0] * v[0], Math.SQRT2 * v[0] * v[1], v[1] * v[1]];
  const dot = (a, b) => a.reduce((s, ai, i) => s + ai * b[i], 0);
  const k = (a, b) => dot(a, b) ** 2;
  const d = slider(ui.controls, 'dimension d', { min: 2, max: 1024, step: 1, value: 256, format: (v) => v.toFixed(0) }, draw);
  const p = slider(ui.controls, 'degree p', { min: 1, max: 8, step: 1, value: 5, format: (v) => v.toFixed(0) }, draw);
  // number of monomials of degree exactly p in d variables: binom(d + p − 1, p)
  const binom = (n, r) => { let s = 1; for (let i = 1; i <= r; i++) s = s * (n - r + i) / i; return s; };
  function draw() {
    const fx = phi(x), fp = phi(xp), prods = fx.map((v, i) => v * fp[i]), sum = prods.reduce((s, v) => s + v, 0), ip = dot(x, xp);
    P.clear().axes({ origin: true });
    P.arrow([0, 0], x, { color: C.base, label: 'x' });
    P.arrow([0, 0], xp, { color: C.orange, label: 'x\'' });
    const vals = [...prods, sum], hi = Math.max(5, ...vals.map(Math.abs)) * 1.15, lo = Math.min(0, ...vals) * 1.15 - hi * 0.05;
    B.setLimits([0, 5], [lo, hi]);
    B.clear().axes({ origin: true, xticks: [] });
    const names = ['x₁²x\'₁²', '2x₁x₂x\'₁x\'₂', 'x₂²x\'₂²', 'sum'];
    vals.forEach((v, i) => {
      const c = i === 3 ? C.green : C.light, x0 = 0.3 + i * 1.15;
      B.line([[x0, 0], [x0 + 0.8, 0], [x0 + 0.8, v], [x0, v]], { color: c, width: 0, fill: c });
      B.text(x0 + 0.4, v >= 0 ? v + (hi - lo) * 0.04 : v - (hi - lo) * 0.04, fmt(v), { align: 'center', size: 11 });
      B.text(x0 + 0.4, lo + (hi - lo) * 0.03, names[i], { align: 'center', size: 10, color: C.gray });
    });
    B.line([[0, ip * ip], [5, ip * ip]], { color: C.black, width: 1, dash: [4, 3] });
    const dist2 = k(x, x) - 2 * k(x, xp) + k(xp, xp);
    const nf = binom(d.get() + p.get() - 1, p.get());
    ui.readout.innerHTML =
      `φ(x) = (${fx.map((v) => fmt(v)).join(', ')}),  φ(x') = (${fp.map((v) => fmt(v)).join(', ')})<br>` +
      `upper road: φ(x)ᵀφ(x') = ${fmt(sum, 4)};  lower road: xᵀx' = ${fmt(ip)}, squared: ${fmt(ip * ip, 4)}<br>` +
      `distance in feature space from kernel values only: ‖φ(x) − φ(x')‖² = k(x,x) − 2k(x,x') + k(x',x') = ${fmt(dist2, 4)}<br>` +
      `(xᵀx')^${p.get()} in d = ${d.get()}: explicit φ has ${nf.toExponential(2)} features, the kernel needs ${d.get()} products, one sum, one power`;
  }
  draw();
}
