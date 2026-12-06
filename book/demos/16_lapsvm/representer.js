// Representer theorem (slide "Labeled and Unlabeled Data (cont.)" and Geek Break "Representer theorem (1/2), (2/2)"):
// f = f_∥ + f_⊥ with f_⊥ ⟂ every k(x_i, ·), so f_⊥(x_i) = 0 and ‖f‖² = ‖f_∥‖² + ‖f_⊥‖² (Pythagoras).
export function mount(el, PR) {
  const { C, Plot, layout, slider, legend, fmt, la, bars, column } = PR;
  const ui = layout(el, {
    title: 'What the samples cannot see',
    caption: 'Samples at −2, 0, 2, kernel e^(−(x − x\')²/2). Blue: f_∥ = 0.6 k(−2, ·) + k(0, ·) − 0.8 k(2, ·). Orange dashed: ' +
      't·f_⊥ with f_⊥ = k(z, ·) minus its projection onto the span of the three sample bumps. Gray: f = f_∥ + t f_⊥. ' +
      'Right: the norms as a right triangle, and the squared norms (Pythagoras: ‖f‖² = ‖f_∥‖² + ‖t f_⊥‖²).',
  });
  const left = column(ui.stage);
  const P = new Plot(left, { width: 420, height: 320, xlim: [-4, 4], ylim: [-1.2, 1.9], xlabel: 'x' });
  legend(left, [[C.base, 'f_∥', '-'], [C.orange, 't f_⊥', '-'], [C.gray, 'f = f_∥ + t f_⊥', '-']]);
  const col = column(ui.stage);
  const T = new Plot(col, { width: 300, height: 190, xlim: [-0.1, 2.9], ylim: [-0.2, 2.2], equal: true, margin: 14 });
  const nb = bars(col, { width: 300, height: 150, ylabel: 'squared norm' });
  const zs = slider(ui.controls, 'z (extra bump)', { min: -3.5, max: 3.5, step: 0.05, value: 1 }, draw);
  const ts = slider(ui.controls, 't (amount of f_⊥)', { min: -2, max: 2, step: 0.05, value: 1 }, draw);
  const xs = [-2, 0, 2], bp = [0.6, 1, -0.8], k = (a, b) => Math.exp(-((a - b) ** 2) / 2);
  const K = xs.map((a) => xs.map((b) => k(a, b)));
  const fpar = (x) => xs.reduce((s, xi, i) => s + bp[i] * k(xi, x), 0);
  function draw() {
    const z = zs.get(), t = ts.get();
    const kz = xs.map((xi) => k(xi, z)), c = la.solve(K, kz);          // projection coefficients c = K⁻¹ (k(x_i, z))_i
    const fperp = (x) => k(z, x) - xs.reduce((s, xi, i) => s + c[i] * k(xi, x), 0);
    const f = (x) => fpar(x) + t * fperp(x);
    const n2par = la.dot(bp, la.matvec(K, bp)), n2perp = Math.max(0, 1 - la.dot(kz, c));   // ‖f_⊥‖² = k(z,z) − k_zᵀK⁻¹k_z
    const cross = xs.reduce((s, xi, i) => s + bp[i] * fperp(xi), 0);                       // ⟨f_∥, f_⊥⟩ = Σ β_i f_⊥(x_i)
    const n2 = n2par + t * t * n2perp + 2 * t * cross;
    P.clear().axes({ origin: true, xticks: [-4, -2, 0, 2, 4] });
    P.fn(fpar, { color: C.base, width: 3 });
    P.fn((x) => t * fperp(x), { color: C.orange, width: 2, dash: [6, 4] });
    P.fn(f, { color: C.gray, width: 2 });
    xs.forEach((xi) => { P.point(xi, f(xi), { color: C.black, r: 4 }); P.point(xi, 0, { color: C.orange, shape: 'ring', r: 5 }); });
    const a = Math.sqrt(n2par), b = Math.abs(t) * Math.sqrt(n2perp);
    T.setLimits([-0.15, a + 1.4], [-0.25, Math.max(b, 0.4) + 0.25], true);
    T.clear();
    T.arrow([0, 0], [a, 0], { color: C.base, label: `‖f_∥‖ = ${fmt(a)}` });
    T.arrow([a, 0], [a, b], { color: C.orange, label: `‖t f_⊥‖ = ${fmt(b)}` });
    T.arrow([0, 0], [a, b], { color: C.gray });
    T.text(a / 2 - 0.1, b / 2 + 0.1, `‖f‖ = ${fmt(Math.sqrt(n2))}`, { align: 'right', size: 11 });
    nb.update([
      { label: '‖f_∥‖²', value: n2par, color: C.base },
      { label: '‖t f_⊥‖²', value: t * t * n2perp, color: C.orange },
      { label: '‖f‖²', parts: [[n2par, C.base], [t * t * n2perp, C.orange], [Math.max(0, 2 * t * cross), C.gray]], highlight: true },
    ]);
    const vmax = Math.max(...xs.map((xi) => Math.abs(fperp(xi))));
    P.tag(P.xlim[0], P.ylim[1], `f_⊥(x_i) = ${fmt(vmax < 1e-9 ? 0 : vmax, 2)} at all samples: f = f_∥ there`, { baseline: 'top', size: 11 });
    ui.readout.textContent = '';
  }
  draw();
}
