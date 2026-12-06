// Rotating whitened sources (slides "Rotation: Gaussian vs. Uniform", Geek Break "Gaussian sources (1/3)-(3/3)",
// "Uncorrelated but Dependent", "Kurtosis (cont.)"): y = R(θ) s stays white for every θ, but only non-Gaussian
// sources reveal the angle -- through kurt(y₁) = κ₁cos⁴θ + κ₂sin⁴θ and E{y₁²y₂²} − 1 = (κ₁+κ₂)/4 · sin²2θ.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, rng, fmt, alpha, gaussPdf } = PR;
  const ui = layout(el, {
    title: 'Rotate two independent sources: what changes?',
    caption: 'Left: y = R(θ) s for 10 000 samples of two independent unit-variance sources. Middle: histogram of y₁ with ' +
      'the standard normal (dashed). Right, over θ: kurt(y₁) (blue) and the dependence test E{y₁²y₂²} − E{y₁²}E{y₂²} ' +
      '(orange) from the samples; dashed: the formulas; dots and values: the current θ. E{y₁y₂} = 0 for every θ (left).',
  });
  const A = new Plot(ui.stage, { width: 300, height: 300, xlim: [-3.5, 3.5], ylim: [-3.5, 3.5], equal: true, xlabel: 'y₁', ylabel: 'y₂' });
  const H = new Plot(ui.stage, { width: 260, height: 300, xlim: [-4, 4], ylim: [0, 0.75], xlabel: 'y₁', ylabel: 'histogram' });
  const K = new Plot(ui.stage, { width: 340, height: 300, xlim: [0, 180], ylim: [-1.5, 4.6], xlabel: 'θ [°]', ylabel: 'statistic' });
  const src = select(ui.controls, 'sources', [['u', 'uniform (κ = −1.2)'], ['l', 'Laplace (κ = +3)'], ['g', 'Gaussian (κ = 0)'],
    ['ug', 's₁ uniform, s₂ Gaussian']], 'u', () => { build(); draw(); }); src.set('u');
  const th = slider(ui.controls, 'rotation θ', { min: 0, max: 180, step: 1, value: 45, format: (v) => v + '°' }, draw);
  const M = 10000;
  let S = [], kap = [0, 0], curve = [];
  const std = (v) => { const m = v.reduce((s, a) => s + a, 0) / v.length; const sd = Math.sqrt(v.reduce((s, a) => s + (a - m) ** 2, 0) / v.length); return v.map((a) => (a - m) / sd); };
  function draw1(r, type) {
    if (type === 'u') return Array.from({ length: M }, () => r.uniform(-1, 1));
    if (type === 'l') return Array.from({ length: M }, () => { const u = r() - 0.5; return -Math.sign(u) * Math.log(1 - 2 * Math.abs(u)); });
    return Array.from({ length: M }, () => r.normal());
  }
  const KAPPA = { u: -1.2, l: 3, g: 0 };
  function stats(c, s) {
    let k4 = 0, d = 0, c12 = 0;
    for (let n = 0; n < M; n++) {
      const y1 = c * S[0][n] - s * S[1][n], y2 = s * S[0][n] + c * S[1][n];
      k4 += y1 ** 4; d += y1 * y1 * y2 * y2; c12 += y1 * y2;
    }
    return [k4 / M - 3, d / M - 1, c12 / M];
  }
  function build() {
    const r = rng(11), t = src.get(), types = t === 'ug' ? ['u', 'g'] : [t, t];
    S = types.map((ty) => std(draw1(r, ty)));
    kap = types.map((ty) => KAPPA[ty]);
    curve = [];
    for (let deg = 0; deg <= 180; deg += 2) { const a = deg * Math.PI / 180; curve.push([deg, ...stats(Math.cos(a), Math.sin(a))]); }
  }
  function draw() {
    const deg = th.get(), a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
    A.clear().axes({ origin: true });
    const y1 = new Array(M);
    for (let n = 0; n < M; n++) {
      y1[n] = c * S[0][n] - s * S[1][n];
      if (n < 2500) A.point(y1[n], s * S[0][n] + c * S[1][n], { r: 1.5, color: alpha(C.base, .5) });
    }
    A.arrow([0, 0], [2.4 * c, 2.4 * s], { color: C.orange, label: 'R e₁' });
    A.arrow([0, 0], [-2.4 * s, 2.4 * c], { color: C.orange, label: 'R e₂' });
    H.clear().axes();
    const nb = 40, h = 8 / nb, cnt = new Array(nb).fill(0);
    for (const v of y1) { const b = Math.floor((v + 4) / h); if (b >= 0 && b < nb) cnt[b]++; }
    cnt.forEach((n, b) => H.line([[-4 + b * h, 0], [-4 + b * h, n / (M * h)], [-4 + (b + 1) * h, n / (M * h)], [-4 + (b + 1) * h, 0]], { color: C.base, width: 0, fill: alpha(C.base, .45) }));
    H.fn((x) => gaussPdf(x, 0, 1), { color: C.black, width: 1.5, dash: [4, 3] });
    K.clear().axes({ xticks: [0, 45, 90, 135, 180] });
    K.line([[0, 0], [180, 0]], { color: C.gray, width: 1 });
    const rad = (d) => d * Math.PI / 180;
    K.fn((d) => kap[0] * Math.cos(rad(d)) ** 4 + kap[1] * Math.sin(rad(d)) ** 4, { color: C.base, width: 1.5, dash: [4, 3] });
    K.fn((d) => (kap[0] + kap[1]) / 4 * Math.sin(2 * rad(d)) ** 2, { color: C.orange, width: 1.5, dash: [4, 3] });
    K.line(curve.map((p) => [p[0], p[1]]), { color: C.base, width: 2.5 });
    K.line(curve.map((p) => [p[0], p[2]]), { color: C.orange, width: 2.5 });
    K.line([[deg, -1.5], [deg, 4.6]], { color: C.black, width: 1 });
    const [k4, dep, c12] = stats(c, s);
    K.point(deg, k4, { color: C.base, r: 4 }).point(deg, dep, { color: C.orange, r: 4 });
    K.tag(2, 4.55, `kurt(y₁) = ${fmt(k4)} (formula ${fmt(kap[0] * c ** 4 + kap[1] * s ** 4)})`, { baseline: 'top', size: 10, color: C.base });
    K.tag(2, 3.95, `E{y₁²y₂²} − 1 = ${fmt(dep)} (formula ${fmt((kap[0] + kap[1]) / 4 * Math.sin(2 * a) ** 2)})`, { baseline: 'top', size: 10, color: C.orange });
    H.tag(3.9, 0.73, `kurt = ${fmt(k4)}`, { align: 'right', baseline: 'top', size: 10, color: C.base });
    A.tag(-3.4, -3.4, `E{y₁y₂} = ${fmt(c12, 2)}`, { baseline: 'bottom', size: 10 });
    ui.readout.textContent = src.get() === 'g' ? 'Gaussian: every angle looks the same, the axes cannot be found' : '';
  }
  build(); draw();
}
