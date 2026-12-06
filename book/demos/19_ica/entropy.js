// Entropy, the Gaussian ceiling and negentropy (slides "Importance of Non-Gaussianity", "Kurtosis (cont.)" sub-/
// supergaussian example, "Negentropy", "The Gaussian Ceiling", "Why Kurtosis Hates Outliers"). Family of unit-variance
// densities p(y) ∝ exp(−|y/a|^β): β = 1 Laplace, β = 2 Gaussian, β → ∞ uniform. H(p) = −∫ p log p is largest for β = 2.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt, alpha, gaussPdf } = PR;
  const ui = layout(el, {
    title: 'Which unit-variance density is the most random?',
    caption: 'Left: the density (blue) and the standard normal (dashed). Right: differential entropy H over the shape β; ' +
      'the Gaussian (β = 2) sits on top, the gray line H(y_Gauss) = ½ log(2πe) is the ceiling. Negentropy J = H(y_Gauss) − H(y) ≥ 0 ' +
      'is the gap (orange). β < 2: supergaussian (spiky, heavy tails, kurt > 0), β > 2: subgaussian (flat, kurt < 0).',
  });
  const P = new Plot(ui.stage, { width: 340, height: 280, xlim: [-4, 4], ylim: [0, 0.9], xlabel: 'y', ylabel: 'p(y)' });
  const E = new Plot(ui.stage, { width: 340, height: 280, xlim: [-0.35, 1.45], ylim: [0.9, 1.5], xlabel: 'shape β (log scale)', ylabel: 'H' });
  const lb0 = Math.log10(0.5), lb1 = Math.log10(20);
  const toBeta = (v) => (v >= 100 ? Infinity : Math.pow(10, lb0 + v / 100 * (lb1 - lb0)));
  const sh = slider(ui.controls, 'shape β', { min: 0, max: 100, step: 1, value: 25, format: (v) => (v >= 100 ? '∞ (uniform)' : fmt(toBeta(v), 3)) }, draw);
  const preset = (b) => () => { sh.set(b === Infinity ? 100 : Math.round((Math.log10(b) - lb0) / (lb1 - lb0) * 100)); draw(); };
  button(ui.controls, 'Laplace (β = 1)', preset(1));
  button(ui.controls, 'Gaussian (β = 2)', preset(2));
  button(ui.controls, 'uniform (β = ∞)', preset(Infinity));
  // log Γ (Lanczos, g = 7)
  const LC = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  function lgamma(x) {
    if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
    x -= 1; let a = LC[0]; const t = x + 7.5;
    for (let i = 1; i < 9; i++) a += LC[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  }
  const HG = 0.5 * Math.log(2 * Math.PI * Math.E);
  function family(b) {             // unit variance: a² = Γ(1/β)/Γ(3/β)
    if (b === Infinity) { const s3 = Math.sqrt(3); return { pdf: (y) => (Math.abs(y) <= s3 ? 1 / (2 * s3) : 0), H: Math.log(2 * s3), kurt: -1.2 }; }
    const a = Math.exp(0.5 * (lgamma(1 / b) - lgamma(3 / b))), lc = Math.log(b / (2 * a)) - lgamma(1 / b);
    return { pdf: (y) => Math.exp(lc - Math.pow(Math.abs(y) / a, b)), H: 1 / b - lc, kurt: Math.exp(lgamma(5 / b) + lgamma(1 / b) - 2 * lgamma(3 / b)) - 3 };
  }
  // E{G(y)} with G = log cosh, by the trapezoidal rule
  const EG = (pdf) => { let s = 0; const L = 30, n = 12000, h = 2 * L / n; for (let i = 0; i <= n; i++) { const y = -L + i * h, w = i === 0 || i === n ? 0.5 : 1; s += w * pdf(y) * Math.log(Math.cosh(y)); } return s * h; };
  const EGnu = EG((y) => gaussPdf(y, 0, 1));
  const curve = [];
  for (let v = 0; v < 100; v += 2) curve.push([lb0 + v / 100 * (lb1 - lb0), family(toBeta(v)).H]);
  function draw() {
    const b = toBeta(sh.get()), f = family(b);
    P.clear().axes();
    P.fn(f.pdf, { color: C.base, width: 2.5 }, 600);
    P.fn((y) => gaussPdf(y, 0, 1), { color: C.black, width: 1.5, dash: [5, 4] });
    E.clear().axes({ xticks: [] });
    for (const t of [0.5, 1, 2, 5, 10, 20]) E.text(Math.log10(t), 0.9, String(t), { size: 10, align: 'center', baseline: 'top', color: C.gray });
    E.text(1.42, 0.9, '∞', { size: 10, align: 'center', baseline: 'top', color: C.gray });
    E.line([[-0.35, HG], [1.45, HG]], { color: C.gray, width: 1.5 });
    E.text(1.43, HG + 0.04, `Gaussian ceiling ½ log(2πe) = ${fmt(HG, 4)}`, { size: 10, color: C.gray, align: 'right' });
    E.line(curve, { color: C.base, width: 2.5 });
    E.point(1.42, Math.log(2 * Math.sqrt(3)), { color: C.base, r: 3 });
    const x = b === Infinity ? 1.42 : Math.log10(b);
    E.line([[x, f.H], [x, HG]], { color: C.orange, width: 3 });
    E.point(x, f.H, { color: C.orange, shape: 's' });
    const J = HG - f.H, Jg = (EG(f.pdf) - EGnu) ** 2;
    // values next to the objects: H and J at the orange gap, the kurtosis in the density plot
    const lft = x > 0.6;
    E.tag(x + (lft ? -0.04 : 0.04), (f.H + HG) / 2, `J = ${fmt(Math.max(J, 0), 3)}`, { align: lft ? 'right' : 'left', color: C.orange, size: 11 });
    E.tag(x + (lft ? -0.04 : 0.04), f.H - 0.015, `H = ${fmt(f.H, 4)}`, { align: lft ? 'right' : 'left', baseline: 'top', size: 10 });
    P.tag(3.9, 0.88, `kurt = ${fmt(f.kurt, 3)} (${f.kurt > 0.01 ? 'super' : f.kurt < -0.01 ? 'sub' : ''}gaussian)`, { align: 'right', baseline: 'top', size: 10, color: C.base });
    ui.readout.textContent = `log-cosh stand-in for J: (E{G(y)} − E{G(ν)})² = ${fmt(Jg, 2)} (up to a factor)`;
  }
  draw();
}
