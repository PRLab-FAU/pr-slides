// Random projections (Geek Breaks "Can a random projection preserve all distances?", "How tightly do the distances
// concentrate?"): m = 40 points in R^d, Φ ∈ R^(k×d) with entries N(0, 1/k); distortion r = ‖Φz‖² / ‖z‖² ~ χ²_k / k.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, rng, fmt, alpha, trace, column } = PR;
  const ui = layout(el, {
    title: 'Johnson–Lindenstrauss: random projections almost preserve distances',
    caption: 'Histogram (blue): the distortion r = ‖Φxᵢ − Φxⱼ‖² / ‖xᵢ − xⱼ‖² of all 780 pairs of 40 random points. Orange: the ' +
      'exact density of χ²_k / k. Green band: ±20 %, red ticks: the smallest and the largest r. Change the target dimension k and the original dimension d. Right: the share of ' +
      'pairs within ±20 % for every k (blue: these points, orange dashed: theory P(0.8 ≤ χ²_k/k ≤ 1.2)); dashed line: the current k.',
  });
  const plot = new Plot(ui.stage, { width: 440, height: 300, xlim: [0, 2.5], ylim: [0, 6], xlabel: 'distortion r', ylabel: 'density' });
  const col = column(ui.stage);
  const share = trace(col, { width: 320, height: 220, xlabel: 'target dimension k', ylabel: 'pairs within ±20 % (%)' });
  const K = 250, M = 40;
  const sax = share.plot.axes.bind(share.plot);
  share.plot.axes = (o = {}) => sax({ ...o, xticks: [0, 50, 100, 150, 200, 250], yticks: [0, 25, 50, 75, 100] });   // fewer ticks
  const ks = slider(ui.controls, 'k', { min: 2, max: K, step: 1, value: 10 }, draw);
  const dsel = select(ui.controls, 'd', [['100', '100'], ['1000', '1000'], ['3000', '3000']], '1000', () => { prepare(); draw(); });
  let seed = 1, Y = null, X2 = null, emp = null;
  button(ui.controls, 'New Φ', () => { seed++; prepare(); draw(); });
  // precompute the projections of all points with K rows of N(0,1) entries; the first k rows / sqrt(k) form Φ
  function prepare() {
    const d = +dsel.get(), r = rng(seed), X = Array.from({ length: M }, () => Float64Array.from({ length: d }, () => r.normal()));
    Y = X.map(() => new Float64Array(K));
    const row = new Float64Array(d);
    for (let l = 0; l < K; l++) {
      for (let j = 0; j < d; j++) row[j] = r.normal();
      for (let i = 0; i < M; i++) { let s = 0; const x = X[i]; for (let j = 0; j < d; j++) s += row[j] * x[j]; Y[i][l] = s; }
    }
    X2 = [];
    for (let i = 0; i < M; i++) for (let j = i + 1; j < M; j++) { let s = 0; for (let t = 0; t < d; t++) s += (X[i][t] - X[j][t]) ** 2; X2.push([i, j, s]); }
    // share of pairs within ±20 % for every k = 1 … K (running sums over the rows of Φ)
    const cnt = new Float64Array(K + 1);
    for (const [i, j, s] of X2) { let q = 0; for (let l = 0; l < K; l++) { q += (Y[i][l] - Y[j][l]) ** 2; if (Math.abs(q / (l + 1) / s - 1) <= 0.2) cnt[l + 1]++; } }
    emp = []; for (let k = 2; k <= K; k++) emp.push([k, 100 * cnt[k] / X2.length]);
  }
  function lgamma(z) {     // Lanczos approximation
    const g = [676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (z < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * z))) - lgamma(1 - z);
    z -= 1; let x = 0.99999999999980993; g.forEach((c, i) => { x += c / (z + i + 1); });
    const t = z + 7.5; return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
  }
  // regularized lower incomplete gamma P(a, x) (series / continued fraction); P(|χ²_k/k − 1| ≤ 0.2) for every k
  function gammp(a, x) {
    if (x <= 0) return 0;
    const lg = lgamma(a);
    if (x < a + 1) { let sum = 1 / a, del = sum, ap = a; for (let n = 0; n < 500; n++) { ap++; del *= x / ap; sum += del; if (Math.abs(del) < Math.abs(sum) * 1e-12) break; } return sum * Math.exp(-x + a * Math.log(x) - lg); }
    let b = x + 1 - a, c = 1e300, dd = 1 / b, hh = dd;
    for (let i = 1; i < 500; i++) { const an = -i * (i - a); b += 2; dd = an * dd + b; if (Math.abs(dd) < 1e-300) dd = 1e-300; c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300; dd = 1 / dd; const de = dd * c; hh *= de; if (Math.abs(de - 1) < 1e-12) break; }
    return 1 - Math.exp(-x + a * Math.log(x) - lg) * hh;
  }
  const theory = [];
  for (let k = 2; k <= K; k++) theory.push([k, 100 * (gammp(k / 2, 0.6 * k) - gammp(k / 2, 0.4 * k))]);
  function draw() {
    const k = ks.get();
    const ratios = X2.map(([i, j, s]) => { let q = 0; for (let l = 0; l < k; l++) q += (Y[i][l] - Y[j][l]) ** 2; return q / k / s; });
    const pdf = (r) => r <= 0 ? 0 : Math.exp(Math.log(k) + (k / 2 - 1) * Math.log(k * r) - k * r / 2 - (k / 2) * Math.log(2) - lgamma(k / 2));
    const nb = 50, w = 2.5 / nb, h = new Array(nb).fill(0);
    ratios.forEach((r) => { const b = Math.floor(r / w); if (b >= 0 && b < nb) h[b]++; });
    const dens = h.map((c) => c / ratios.length / w), top = Math.max(...dens, pdf(1), 1.2) * 1.3;
    plot.setLimits([0, 2.5], [0, top]); plot.clear();
    plot.line([[0.8, 0], [1.2, 0], [1.2, top], [0.8, top]], { fill: alpha(C.green, .12), width: 0 });
    plot.axes();
    dens.forEach((v, b) => { if (v > 0) plot.line([[b * w, 0], [(b + 1) * w, 0], [(b + 1) * w, v], [b * w, v]], { fill: alpha(C.base, .55), color: C.base, width: 1 }); });
    plot.fn(pdf, { color: C.orange, width: 2.5, domain: [0.005, 2.5] });
    const inside = ratios.filter((r) => Math.abs(r - 1) <= 0.2).length / ratios.length;
    const lo = Math.min(...ratios), hi = Math.max(...ratios);
    for (const v of [lo, hi]) if (v < 2.5) plot.line([[v, 0], [v, top * 0.06]], { color: C.red, width: 2 });
    plot.tag(2.5, top, `r from ${fmt(lo, 2)} to ${fmt(hi, 2)}`, { align: 'right', baseline: 'top', color: C.red, size: 10 });
    plot.tag(2.5, top * 0.9, `Var[r] = 2/k = ${fmt(2 / k)}`, { align: 'right', baseline: 'top', color: C.orange, size: 10 });
    share.update([{ points: theory, color: C.orange, dash: [4, 3] }, { points: emp, color: C.base }], { mark: k, xlim: [0, K], ylim: [0, 122] });
    share.plot.point(k, 100 * inside, { color: C.red, r: 5 });
    share.plot.tag(K, 122, `k = ${k}: ${fmt(100 * inside)} % within ±20 %`, { align: 'right', baseline: 'top', color: C.red });
    ui.readout.textContent = '';
  }
  prepare(); draw();
}
