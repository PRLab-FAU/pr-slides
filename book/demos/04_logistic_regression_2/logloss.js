// The log loss of one sample (Geek Breaks "Likelihood vs. loss (2/2)", "Gradients by hand? (1/2), (2/2)"):
// ℓ = −(y log g(z) + (1−y) log(1 − g(z))), z = θᵀx; ∂ℓ/∂z = g(z) − y; compared with the perceptron loss; and the naive
// float32 computation for y = 0 that hits log 0 from z ≈ 16.6 on.
export function mount(el, PR) {
  const { C, Plot, layout, select, checkbox, fmt, sigmoid } = PR;
  const ui = layout(el, {
    title: 'Binary cross-entropy (log loss) of one sample',
    caption: 'Left: ℓ(z) for y = 1 (blue) and y = 0 (orange); dashed: the asymptotes |z|; gray: the perceptron loss ' +
      'max(0, −(2y−1)z) of the selected label. Drag the black point; the thin black line is the tangent, its slope ' +
      'is ∂ℓ/∂z = g(z) − y. Right: the loss for y = 0 computed exactly (blue) and ' +
      'naively in single precision as −log(1 − g(z)) (orange) -- rounding steps, then log 0 = ∞.',
  });
  const L = new Plot(ui.stage, { width: 400, height: 290, xlim: [-5, 5], ylim: [0, 6.6], xlabel: 'z = θᵀx', ylabel: 'ℓ' });
  const R = new Plot(ui.stage, { width: 300, height: 290, xlim: [0, 18], ylim: [0, 19], xlabel: 'z (label y = 0)', ylabel: 'ℓ' });
  let y = 1, z = 2;
  select(ui.controls, 'label', [['1', 'y = 1'], ['0', 'y = 0']], '1', (v) => { y = +v; draw(); });
  const perc = checkbox(ui.controls, 'perceptron loss', true, draw);
  const sp = (t) => Math.max(t, 0) + Math.log1p(Math.exp(-Math.abs(t)));       // log(1 + e^t), stable
  const loss = (t, lab) => (lab ? sp(-t) : sp(t));
  L.draggable(() => [z, loss(z, y)], (t) => { z = t; draw(); });
  // naive single precision: s = g(z) rounded to float32, then −log(1 − s)
  const f = Math.fround;
  const naive = (t) => { const s = f(1 / f(1 + f(Math.exp(-t)))); return -Math.log(f(1 - s)); };
  function draw() {
    L.clear().axes();
    L.line([[0, 0], [5, 5]], { color: C.lightgray, width: 1.5, dash: [5, 4] }); L.line([[0, 0], [-5, 5]], { color: C.lightgray, width: 1.5, dash: [5, 4] });
    if (perc.get()) L.fn((t) => Math.max(0, -(2 * y - 1) * t), { color: C.gray, width: 2 });
    L.fn((t) => loss(t, 1), { color: C.base, width: y ? 3 : 1.5 });
    L.fn((t) => loss(t, 0), { color: C.orange, width: y ? 1.5 : 3 });
    const l = loss(z, y), s = sigmoid(z);
    L.point(0, Math.log(2), { color: C.black, r: 3, label: 'log 2' });
    const d = s - y, dz = 0.9;
    L.line([[z - dz, l - d * dz], [z + dz, l + d * dz]], { color: C.black, width: 1.5 });
    L.point(z, l, { color: C.black, r: 6 });
    L.tag(-4.9, 6.5, `ℓ = ${fmt(l, 4)} nats` + (perc.get() ? `,  perceptron ${fmt(Math.max(0, -(2 * y - 1) * z))}` : ''), { baseline: 'top' });
    L.tag(-4.9, 5.9, `g(z) = ${fmt(s, 4)},  slope g(z) − y = ${fmt(d, 4)}`, { baseline: 'top' });
    // right: exact vs naive float32, y = 0
    R.clear().axes();
    R.fn((t) => sp(t), { color: C.base, width: 3 });
    const pts = []; let inf = null;
    for (let t = 0; t <= 18; t += 0.01) { const v = naive(t); if (!isFinite(v)) { inf = t; break; } pts.push([t, v]); }
    R.line(pts, { color: C.orange, width: 2 });
    if (inf !== null) { const last = pts[pts.length - 1]; R.arrow([inf, last[1]], [inf, 18.8], { color: C.orange, width: 2 }); R.tag(inf - 0.4, 18.6, `∞ at z = ${fmt(inf, 3)}`, { color: C.orange, align: 'right', baseline: 'top' }); }
    const auto = (-y / s + (1 - y) / (1 - s)) * s * (1 - s);
    ui.readout.textContent = `chain rule: ∂ℓ/∂s · ∂s/∂z = ${fmt(-y / s + (1 - y) / (1 - s), 4)} · ${fmt(s * (1 - s), 4)} = ${fmt(auto, 4)}`;
  }
  draw();
}
