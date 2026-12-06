// Mutual information and negentropy (slides "Mutual Information", "Mutual Information as Overlap", "Mutual Information
// (cont.)"): for whitened data y = R(θ) s, MI(y) = H(y₁) + H(y₂) − H(y), and H(y) = H(s) does not depend on θ
// (det R = 1). So MI = C − J(y₁) − J(y₂): minimizing MI = maximizing the negentropy of the components.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, rng, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Mutual information of two rotated components',
    caption: 'Left: mnemonic -- the circles are H(y₁) and H(y₂), their overlap the mutual information (pulled apart: ' +
      'independent). Right, over θ: MI(y) (orange) and J(y₁) + J(y₂) (blue), both estimated from 20 000 samples (m-spacing estimator); their sum ' +
      'is the constant C = 2 H(y_Gauss) − H(y) (gray). Dots and values: the current θ.',
  });
  const V = new Plot(ui.stage, { width: 280, height: 220, xlim: [-2.6, 2.6], ylim: [-1.6, 1.6], equal: true });
  const K = new Plot(ui.stage, { width: 360, height: 260, xlim: [0, 90], ylim: [-0.05, 0.58], xlabel: 'θ [°]', ylabel: 'nats' });
  const src = select(ui.controls, 'sources', [['u', 'uniform'], ['l', 'Laplace'], ['g', 'Gaussian']], 'u', () => { build(); draw(); }); src.set('u');
  const th = slider(ui.controls, 'rotation θ', { min: 0, max: 90, step: 1, value: 45, format: (v) => v + '°' }, draw);
  const M = 20000, HG = 0.5 * Math.log(2 * Math.PI * Math.E);
  let S = [], curve = [], HS0 = 0;
  const std = (v) => { const m = v.reduce((s, a) => s + a, 0) / v.length; const sd = Math.sqrt(v.reduce((s, a) => s + (a - m) ** 2, 0) / v.length); return v.map((a) => (a - m) / sd); };
  // m-spacing (Vasicek) estimate of the differential entropy from sorted samples
  function Hest(v) {
    const x = Float64Array.from(v).sort(), n = x.length, m = 100;
    let H = 0; for (let i = 0; i < n; i++) H += Math.log(n / (2 * m) * (x[Math.min(n - 1, i + m)] - x[Math.max(0, i - m)]));
    return H / n;
  }
  function at(deg) {
    const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), y1 = new Float64Array(M), y2 = new Float64Array(M);
    for (let n = 0; n < M; n++) { y1[n] = c * S[0][n] - s * S[1][n]; y2[n] = s * S[0][n] + c * S[1][n]; }
    const H1 = Hest(y1), H2 = Hest(y2), Hy = HS0;   // H(y) = H(s) = H(s₁) + H(s₂) for every θ
    return { H1, H2, Hy, MI: H1 + H2 - Hy, J: 2 * HG - H1 - H2 };
  }
  function build() {
    const r = rng(21), t = src.get();
    const one = t === 'u' ? () => r.uniform(-1, 1) : t === 'l' ? () => { const u = r() - 0.5; return -Math.sign(u) * Math.log(1 - 2 * Math.abs(u)); } : () => r.normal();
    S = [std(Array.from({ length: M }, one)), std(Array.from({ length: M }, one))];
    HS0 = Hest(S[0]) + Hest(S[1]);
    curve = []; for (let d = 0; d <= 90; d += 3) curve.push([d, at(d)]);
  }
  function draw() {
    const v = at(th.get()), C0 = 2 * HG - HS0;
    const share = Math.max(0, Math.min(1, v.MI / 0.4)), dist = 2.1 - 1.3 * share;
    V.clear();
    for (const [cx, col, lab] of [[-dist / 2, C.base, 'H(y₁)'], [dist / 2, C.orange, 'H(y₂)']]) {
      V.line(Array.from({ length: 73 }, (_, k) => [cx + Math.cos(k * Math.PI / 36), Math.sin(k * Math.PI / 36)]), { color: col, width: 2, fill: alpha(col, .18) });
      V.text(cx + (cx < 0 ? -0.5 : 0.5), 1.25, lab, { align: 'center', color: col });
    }
    V.text(0, -1.35, `overlap = MI = ${fmt(Math.max(v.MI, 0), 2)} nats`, { align: 'center' });
    K.clear().axes({ xticks: [0, 15, 30, 45, 60, 75, 90] });
    K.line([[0, C0], [90, C0]], { color: C.gray, width: 1.5, dash: [5, 4] });
    K.line(curve.map(([d, q]) => [d, q.MI]), { color: C.orange, width: 2.5 });
    K.line(curve.map(([d, q]) => [d, q.J]), { color: C.base, width: 2.5 });
    K.line([[th.get(), -0.05], [th.get(), 0.46]], { color: C.black, width: 1 });
    K.point(th.get(), v.MI, { color: C.orange, r: 4 }).point(th.get(), v.J, { color: C.base, r: 4 });
    K.tag(1, 0.57, `MI = ${fmt(v.MI, 2)}`, { baseline: 'top', color: C.orange, size: 10 });
    K.tag(1, 0.52, `J(y₁) + J(y₂) = ${fmt(v.J, 2)}`, { baseline: 'top', color: C.base, size: 10 });
    K.tag(89, 0.57, `MI + ΣJ = ${fmt(v.MI + v.J, 3)}`, { align: 'right', baseline: 'top', color: C.gray, size: 10 });
    K.tag(89, 0.52, `C = ${fmt(C0, 3)}`, { align: 'right', baseline: 'top', color: C.gray, size: 10 });
    ui.readout.textContent = `θ = ${th.get()}°:  H(y₁) = ${fmt(v.H1, 4)},  H(y₂) = ${fmt(v.H2, 4)},  H(y) = ${fmt(v.Hy, 4)}`;
  }
  build(); draw();
}
