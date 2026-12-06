// The exponential family (slides "Exponential Family", the canonical-form table, the hypergeometric counterexample and
// the Geek Breaks "What does b(θ) do?"): p(x; θ, φ) = exp((θx − b(θ))/a(φ) + c(x, φ)); E[x] = b'(θ), Var[x] = a(φ) b''(θ).
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, fmt, sigmoid, alpha } = PR;
  const ui = layout(el, {
    title: 'Members of the exponential family and their log-partition function b(θ)',
    caption: 'Left: the pdf or pmf for the chosen parameter (the dashed line marks the mean). Right: b(θ) with the tangent ' +
      'at the current natural parameter θ -- its slope b\'(θ) is the mean E[x]. Below: mean and variance from b (orange) and ' +
      'computed numerically from the distribution (blue). Choose the family and move its parameter.',
  });
  const L = new Plot(ui.stage, { width: 340, height: 250, xlim: [0, 1], ylim: [0, 1], xlabel: 'x' });
  const R = new Plot(ui.stage, { width: 340, height: 250, xlim: [-3, 3], ylim: [0, 4], xlabel: 'θ', ylabel: 'b(θ)' });
  const MP = new Plot(ui.stage, { width: 340, height: 200, xlim: [0, 4], ylim: [0, 1], ylabel: 'moments' });
  // bar chart that also shows negative values (the mean of a Gaussian): items [{label, sub, value, color}]
  const mom = { update(items) {
    const neg = items.some((it) => it.value < -1e-12), M = Math.max(0.5, ...items.map((it) => Math.abs(it.value))) * (neg ? 2 : 1.6);
    MP.setLimits([0, items.length], [neg ? -M : -0.12 * M, M]);
    MP.clear().axes({ xticks: [], grid: false });
    MP.line([[0, 0], [items.length, 0]], { color: C.gray, width: 1 });
    items.forEach((it, i) => {
      const v = it.value;
      if (Math.abs(v) > 1e-12) MP.line([[i + 0.2, 0], [i + 0.8, 0], [i + 0.8, v], [i + 0.2, v]], { color: it.color, width: 1, fill: alpha(it.color, 0.75) });
      MP.text(i + 0.5, v >= 0 ? v + 0.02 * M : v - 0.02 * M, fmt(v, 3), { align: 'center', baseline: v >= 0 ? 'bottom' : 'top' });
      MP.text(i + 0.5, M * 0.97, it.label, { align: 'center', baseline: 'top', size: 10, color: C.gray });
    });
  } };
  const lfact = (k) => { let s = 0; for (let i = 2; i <= k; i++) s += Math.log(i); return s; };
  const lchoose = (n, k) => (k < 0 || k > n ? -Infinity : lfact(n) - lfact(k) - lfact(n - k));
  const sp = (t) => Math.max(t, 0) + Math.log1p(Math.exp(-Math.abs(t)));
  const N_H = 40, n_H = 10;
  // per family: parameter slider, θ(par), b, b', b'', a(φ), density (discrete support or continuous), plot ranges
  const FAM = {
    gauss: { name: 'Gaussian N(x; μ, 1)', par: ['μ', -2, 2, 0.05, 0], theta: (m) => m, b: (t) => t * t / 2, b1: (t) => t, b2: () => 1, a: 1,
      pdf: (x, m) => Math.exp(-0.5 * (x - m) ** 2) / Math.sqrt(2 * Math.PI), xr: [-4.5, 4.5], tr: [-3, 3],
      canon: 'θ = μ, b(θ) = θ²/2, a(φ) = σ² = 1, c = −x²/2 − ½log 2π' },
    bern: { name: 'Bernoulli p^x(1−p)^(1−x)', par: ['p', 0.02, 0.98, 0.01, 0.73], theta: (p) => Math.log(p / (1 - p)), b: sp, b1: sigmoid,
      b2: (t) => sigmoid(t) * (1 - sigmoid(t)), a: 1, pmf: (k, p) => (k ? p : 1 - p), support: () => [0, 1], xr: [-0.6, 1.6], tr: [-4, 4],
      canon: 'θ = log(p/(1−p)) (the logit), b(θ) = log(1 + e^θ), a = 1, c = 0' },
    binom: { name: 'Binomial B(k; p, 20)', par: ['p', 0.02, 0.98, 0.01, 0.3], theta: (p) => Math.log(p / (1 - p)), b: (t) => 20 * sp(t),
      b1: (t) => 20 * sigmoid(t), b2: (t) => 20 * sigmoid(t) * (1 - sigmoid(t)), a: 1,
      pmf: (k, p) => Math.exp(lchoose(20, k) + k * Math.log(p) + (20 - k) * Math.log(1 - p)), support: () => [...Array(21).keys()], xr: [-0.7, 20.7], tr: [-4, 4],
      canon: 'θ = log(p/(1−p)), b(θ) = n·log(1 + e^θ), a = 1, c = log C(n, k)' },
    pois: { name: 'Poisson λ^k e^(−λ)/k!', par: ['λ', 0.5, 15, 0.1, 3], theta: Math.log, b: Math.exp, b1: Math.exp, b2: Math.exp, a: 1,
      pmf: (k, l) => Math.exp(k * Math.log(l) - l - lfact(k)), support: () => [...Array(26).keys()], xr: [-0.7, 25.7], tr: [-1, 3],
      canon: 'θ = log λ, b(θ) = e^θ, a = 1, c = −log k!' },
    expo: { name: 'Exponential λe^(−λx)', par: ['λ', 0.3, 4, 0.05, 1], theta: (l) => -l, b: (t) => -Math.log(-t), b1: (t) => -1 / t, b2: (t) => 1 / (t * t), a: 1,
      pdf: (x, l) => (x < 0 ? 0 : l * Math.exp(-l * x)), xr: [-0.3, 6], tr: [-4.5, -0.2],
      canon: 'θ = −λ, b(θ) = −log(−θ), a = 1, c = 0' },
    hyper: { name: 'Hypergeometric (counterexample)', par: ['M', 0, 40, 1, 8], pmf: (k, M) => Math.exp(lchoose(M, k) + lchoose(N_H - M, n_H - k) - lchoose(N_H, n_H)),
      support: (M) => { const s = []; for (let k = Math.max(0, n_H + M - N_H); k <= Math.min(n_H, M); k++) s.push(k); return s; }, xr: [-0.7, 10.7] },
  };
  let key = 'bern';   // current family
  select(ui.controls, 'family', Object.entries(FAM).map(([k, f]) => [k, f.name]), key, (v) => { key = v; draw(); });
  const sl = {};
  for (const [k, f] of Object.entries(FAM)) { sl[k] = slider(ui.controls, f.par[0], { min: f.par[1], max: f.par[2], step: f.par[3], value: f.par[4] }, draw); }
  function draw() {
    const f = FAM[key], par = sl[key].get();
    for (const k in sl) sl[k].el.style.display = k === key ? '' : 'none';
    // left: the distribution, with mean and variance computed numerically
    let mean = 0, m2 = 0, ymax = 0, pts = [];
    if (f.pmf) {
      const sup = key === 'hyper' ? [...Array(n_H + 1).keys()] : f.support(par);
      pts = sup.map((k) => [k, f.pmf(k, par)]);
    } else {
      for (let x = f.xr[0]; x <= f.xr[1] + 40; x += 0.01) pts.push([x, f.pdf(x, par)]);   // the tail for the moments
    }
    const w = f.pmf ? 1 : 0.01;
    for (const [x, p] of pts) { if (!(p > 0)) continue; mean += w * x * p; m2 += w * x * x * p; ymax = Math.max(ymax, p); }
    if (!f.pmf) pts = pts.filter(([x]) => x <= f.xr[1]);
    L.setLimits(f.xr, [0, Math.max(ymax * 1.15, 0.05)]);
    L.clear().axes();
    if (f.pmf) {
      for (const [x, p] of pts) if (p > 0) L.line([[x - 0.3, 0], [x + 0.3, 0], [x + 0.3, p], [x - 0.3, p]], { color: C.base, width: 1, fill: C.base });
    } else L.line(pts, { color: C.base, width: 2.5 });
    L.hyperplane([1, 0], -mean, { color: C.orange, width: 1.5, dash: [5, 4] });
    const vr = m2 - mean * mean;
    if (key === 'hyper') {
      const sup = f.support(par);
      R.setLimits([0, 1], [0, 1]); R.clear();
      R.text(0.5, 0.62, 'no canonical form:', { align: 'center', size: 13 });
      R.text(0.5, 0.5, `support k = ${sup[0]} … ${sup[sup.length - 1]} depends on M,`, { align: 'center' });
      R.text(0.5, 0.4, 'but e^(…) is never 0', { align: 'center' });
      mom.update([{ label: 'mean = nM/N', value: mean, color: C.base }, { label: 'variance', value: vr, color: C.base }]);
      ui.readout.textContent = `N = ${N_H}, n = ${n_H}, M = ${par}: not in the exponential family`;
      return;
    }
    // right: b(θ) with the tangent at θ
    const th = f.theta(par), [t0, t1] = f.tr;
    let bmin = Infinity, bmax = -Infinity;
    for (let t = t0; t <= t1; t += (t1 - t0) / 100) { const v = f.b(t); bmin = Math.min(bmin, v); bmax = Math.max(bmax, v); }
    const top = bmax * 1.2 + 0.15;   // headroom for the tag
    R.setLimits([t0, t1], [Math.min(0, bmin), top]);
    R.clear().axes();
    R.fn(f.b, { color: C.base, width: 3 });
    const bt = f.b(th), s = f.b1(th), dt = (t1 - t0) * 0.18;
    R.line([[th - dt, bt - s * dt], [th + dt, bt + s * dt]], { color: C.orange, width: 2.5 });
    R.point(th, bt, { color: C.orange });
    R.tag(t0 + 0.02 * (t1 - t0), top, `θ = ${fmt(th)}:  b(θ) = ${fmt(bt)},  slope b'(θ) = ${fmt(s)}`, { baseline: 'top' });
    mom.update([
      { label: "b'(θ)", value: s, color: C.orange }, { label: 'mean', value: mean, color: C.base },
      { label: "a·b''(θ)", value: f.a * f.b2(th), color: C.orange }, { label: 'variance', value: vr, color: C.base },
    ]);
    ui.readout.textContent = f.canon;
  }
  draw();
}
