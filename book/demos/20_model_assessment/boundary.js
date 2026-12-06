// Bias and variance for classification (slides "Bias and Variance for Classification" (1/6)-(5/6)): at one input x the
// learned discriminant g(x; D) varies with the training set, p(g) Gaussian with mean E_D{g} and standard deviation σ.
// Boundary error p(g ≠ y_B) = Φ[sgn(F − ½)(E_D{g} − ½) / σ], Φ the upper tail of N(0, 1).
export function mount(el, PR) {
  const { C, Plot, layout, slider, fmt, alpha, gaussPdf } = PR;
  const ui = layout(el, {
    title: 'Boundary error: bias and variance multiply',
    caption: 'Left: p(g) over the training sets; black line: the true posterior F(x), dashed: the Bayes threshold ½; red area: ' +
      'training sets whose g falls on the other side of ½ than the Bayes decision. Right: boundary error over σ for the current ' +
      'mean (blue) and for the mean mirrored at ½ (orange).',
  });
  const L = new Plot(ui.stage, { width: 340, height: 260, xlim: [0, 1], ylim: [0, 9], xlabel: 'g(x; D)', ylabel: 'p(g)' });
  const R = new Plot(ui.stage, { width: 340, height: 260, xlim: [0, 0.4], ylim: [0, 1], xlabel: 'σ = var(g)^½', ylabel: 'boundary error' });
  const Fs = slider(ui.controls, 'F(x) = p(y = 1 | x)', { min: 0, max: 1, step: 0.01, value: 0.7 }, draw);
  const Es = slider(ui.controls, 'E_D{g}', { min: 0, max: 1, step: 0.01, value: 0.6 }, draw);
  const Ss = slider(ui.controls, 'σ', { min: 0.01, max: 0.4, step: 0.01, value: 0.05 }, draw);
  // upper tail Φ(t) = ½ erfc(t/√2), erfc after Abramowitz & Stegun 7.1.26
  const erfc = (z) => { const t = 1 / (1 + 0.3275911 * Math.abs(z)); const y = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-z * z); return z >= 0 ? y : 2 - y; };
  const Phi = (t) => 0.5 * erfc(t / Math.SQRT2);
  const err = (F, E, s) => Phi(Math.sign(F - 0.5 || 1) * (E - 0.5) / s);
  function draw() {
    const F = Fs.get(), E = Es.get(), s = Ss.get(), yB = F >= 0.5 ? 1 : -1;
    L.setLimits([0, 1], [0, Math.max(2.2, 1.15 * gaussPdf(0, 0, s))]);
    L.clear();
    L.field((g, y) => (y < gaussPdf(g, E, s) && (yB > 0 ? g < 0.5 : g >= 0.5) ? alpha(C.red, .45) : null), 3);
    L.axes();
    L.fn((g) => gaussPdf(g, E, s), { color: C.base, width: 2.5 });
    L.line([[0.5, 0], [0.5, L.ylim[1]]], { color: C.gray, width: 1.5, dash: [5, 4] });
    L.line([[F, 0], [F, L.ylim[1]]], { color: C.black, width: 2 });
    L.text(F + 0.01, L.ylim[1] * 0.92, 'F(x)', { size: 11 });
    R.clear().axes();
    R.fn((t) => err(F, E, t), { color: C.base, width: 2.5, domain: [0.005, 0.4] });
    R.fn((t) => err(F, 1 - E, t), { color: C.orange, width: 2, domain: [0.005, 0.4] });
    R.line([[0, 0.5], [0.4, 0.5]], { color: C.gray, width: 1, dash: [4, 4] });
    R.point(s, err(F, E, s), { color: C.base, r: 5 });
    const b = Math.sign(F - 0.5 || 1) * (E - 0.5);
    ui.readout.textContent = `Bayes decision: ${yB > 0 ? '+1' : '−1'};  boundary bias = ${fmt(b, 3)},  σ = ${fmt(s)}:  ` +
      `p(g ≠ y_B) = Φ(${fmt(b / s, 3)}) = ${fmt(err(F, E, s), 3)}  --  ` +
      (b > 0 ? 'correct side: less variance always helps' : b < 0 ? 'wrong side: more variance even helps' : 'on the threshold: a coin flip');
  }
  draw();
}
