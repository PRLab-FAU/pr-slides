// Fisher transform (slides "Fisher Transform", "Mean Difference vs. Fisher Direction", "PCA vs. LDA on the Same Data",
// Geek Breaks "The Rayleigh quotient (2/4)-(4/4)"). Example of the slides: S_W = R(40°) diag(1.6², 0.35²) R(40°)ᵀ,
// μ₁ = (0, 0), μ₂ = (1.2, −0.4). J(r) = (rᵀ(μ₂ − μ₁))² / (rᵀ S_W r).
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, rng, la, fmt, alpha, gaussPdf, column } = PR;
  const ui = layout(el, {
    title: 'Fisher\'s criterion J(r): mean difference, Fisher direction and PCA',
    caption: 'Left: two classes with the same covariance S_W (ellipses: 1σ and 2σ), the projection direction r (blue) and the ' +
      'projection line. Drag the class means. Upper right: the projected class densities on r. Lower right: J(φ) for every direction ' +
      '(blue), its numerator (orange) and denominator (green), both scaled to the maximum of J; the dot marks the current r.',
  });
  const L = new Plot(ui.stage, { width: 340, height: 340, xlim: [-3, 3.5], ylim: [-3, 3], equal: true, xlabel: 'x₁', ylabel: 'x₂' });
  const right = column(ui.stage);
  const P = new Plot(right, { width: 340, height: 165, xlim: [-3, 3], ylim: [0, 1.3], xlabel: 'x̃ = rᵀx' });
  const J = new Plot(right, { width: 340, height: 185, xlim: [0, 180], ylim: [0, 11], xlabel: 'φ (°)', ylabel: 'J' });
  const t = 40 * Math.PI / 180, c = Math.cos(t), s = Math.sin(t), a = 1.6 ** 2, b = 0.35 ** 2;
  const SW = [[a * c * c + b * s * s, (a - b) * c * s], [(a - b) * c * s, a * s * s + b * c * c]];
  let mu = [[0, 0], [1.2, -0.4]];
  mu.forEach((_, k) => L.draggable(() => mu[k], (x, y) => { mu[k] = [x, y]; draw(); }));
  const ang = slider(ui.controls, 'angle φ of r (°)', { min: 0, max: 180, step: 0.1, value: 161.6 }, draw);
  const deg = (v) => +(((Math.atan2(v[1], v[0]) * 180 / Math.PI) % 180 + 180) % 180).toFixed(1);
  const dmu = () => la.sub(mu[1], mu[0]);
  button(ui.controls, 'Mean difference', () => { ang.set(deg(dmu())); draw(); });
  button(ui.controls, 'Fisher r* ∝ S_W⁻¹(μ₂−μ₁)', () => { ang.set(deg(la.solve(SW, dmu()))); draw(); });
  button(ui.controls, 'PCA (pooled cloud)', () => {
    const d = dmu(), Sp = SW.map((row, i) => row.map((v, j) => v + 0.25 * d[i] * d[j]));
    ang.set(deg(la.eigSym(Sp).vectors[0])); draw();
  });
  const r0 = rng(5), Z = Array.from({ length: 40 }, () => r0.gauss2([0, 0], SW));
  const Jof = (r) => { const d = dmu(), num = la.dot(r, d) ** 2, den = la.dot(r, la.matvec(SW, r)); return { num, den, J: num / den }; };
  function draw() {
    const th = ang.get() * Math.PI / 180, r = [Math.cos(th), Math.sin(th)];
    L.clear(); L.axes();
    mu.forEach((m, k) => {
      Z.forEach((z) => L.point(m[0] + z[0], m[1] + z[1], { color: alpha(k ? C.orange : C.base, .5), shape: k ? 's' : 'o', r: 2.5 }));
      for (const q of [1, 2]) L.ellipse(m, SW, q, { color: k ? C.orange : C.base, width: 1.5 });
    });
    const d = dmu(), rf = la.solve(SW, d), nf = Math.hypot(...rf);
    L.arrow(mu[0], mu[1], { color: C.gray, width: 1.5 });
    L.line([la.scale(r, -6), la.scale(r, 6)], { color: alpha(C.blue, .5), width: 1.5 });
    L.arrow([0, 0], la.scale(r, 2), { color: C.blue, label: 'r' });
    L.line([[0, 0], la.scale(rf, 2 / nf)], { color: C.blue, width: 1, dash: [3, 3] });
    const { num, den, J: jv } = Jof(r), sd = Math.sqrt(den), pm = mu.map((m) => la.dot(r, m));
    const lo = Math.min(...pm) - 3.5 * sd, hi = Math.max(...pm) + 3.5 * sd;
    const ptop = 0.62 / sd;
    P.setLimits([lo, hi], [0, ptop]); P.clear(); P.axes({ grid: false, yticks: [] });
    pm.forEach((m, k) => P.fn((x) => gaussPdf(x, m, sd), { color: k ? C.orange : C.base, width: 2.5, fill: alpha(k ? C.orange : C.base, .2) }));
    P.tag(lo, ptop, `(rᵀ(μ₂−μ₁))² = ${fmt(num)}`, { baseline: 'top', color: C.orange, size: 10 });
    P.tag(hi, ptop, `rᵀS_W r = ${fmt(den)}`, { align: 'right', baseline: 'top', color: C.green, size: 10 });
    // J over all directions
    const curve = []; let jmax = 0;
    for (let p = 0; p <= 180; p += 0.5) { const q = p * Math.PI / 180, v = Jof([Math.cos(q), Math.sin(q)]); curve.push([p, v]); jmax = Math.max(jmax, v.J); }
    const nmax = Math.max(...curve.map((p) => p[1].num)), dmax = Math.max(...curve.map((p) => p[1].den)), top = jmax * 1.35 || 1;
    J.setLimits([0, 180], [0, top]); J.clear(); J.axes();
    J.line(curve.map(([p, v]) => [p, v.num / nmax * jmax]), { color: C.orange, width: 1.5, dash: [4, 3] });
    J.line(curve.map(([p, v]) => [p, v.den / dmax * jmax]), { color: C.green, width: 1.5, dash: [4, 3] });
    J.line(curve.map(([p, v]) => [p, v.J]), { color: C.blue, width: 2.5 });
    J.line([[ang.get(), 0], [ang.get(), top]], { color: C.black, width: 1, dash: [3, 3] });
    J.point(ang.get(), jv, { color: C.red });
    J.tag(0, top, `J = ${fmt(jv)}`, { baseline: 'top', color: C.red, size: 12 });
    J.tag(180, top, `max ${fmt(jmax)} at ${fmt(deg(rf))}°`, { align: 'right', baseline: 'top', color: C.blue, size: 10 });
    ui.readout.textContent = '';
  }
  draw();
}
