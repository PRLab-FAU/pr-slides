// Random projections (Geek Breaks "Can a random projection preserve all distances?", "How tightly do the distances
// concentrate?"): m = 40 points in R^d, Φ ∈ R^(k×d) with entries N(0, 1/k); distortion r = ‖Φz‖² / ‖z‖² ~ χ²_k / k.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, button, rng, fmt, alpha } = PR;
  const ui = layout(el, {
    title: 'Johnson–Lindenstrauss: random projections almost preserve distances',
    caption: 'Histogram (blue): the distortion r = ‖Φxᵢ − Φxⱼ‖² / ‖xᵢ − xⱼ‖² of all 780 pairs of 40 random points. Orange: the ' +
      'exact density of χ²_k / k. Green band: ±20 %. Change the target dimension k and the original dimension d.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 300, xlim: [0, 2.5], ylim: [0, 6], xlabel: 'distortion r', ylabel: 'density' });
  const K = 250, M = 40;
  const ks = slider(ui.controls, 'k', { min: 2, max: K, step: 1, value: 10 }, draw);
  const dsel = select(ui.controls, 'd', [['100', '100'], ['1000', '1000'], ['3000', '3000']], '1000', () => { prepare(); draw(); });
  let seed = 1, Y = null, X2 = null;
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
  }
  function lgamma(z) {     // Lanczos approximation
    const g = [676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (z < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * z))) - lgamma(1 - z);
    z -= 1; let x = 0.99999999999980993; g.forEach((c, i) => { x += c / (z + i + 1); });
    const t = z + 7.5; return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
  }
  function draw() {
    const k = ks.get();
    const ratios = X2.map(([i, j, s]) => { let q = 0; for (let l = 0; l < k; l++) q += (Y[i][l] - Y[j][l]) ** 2; return q / k / s; });
    const pdf = (r) => r <= 0 ? 0 : Math.exp(Math.log(k) + (k / 2 - 1) * Math.log(k * r) - k * r / 2 - (k / 2) * Math.log(2) - lgamma(k / 2));
    const nb = 50, w = 2.5 / nb, h = new Array(nb).fill(0);
    ratios.forEach((r) => { const b = Math.floor(r / w); if (b >= 0 && b < nb) h[b]++; });
    const dens = h.map((c) => c / ratios.length / w), top = Math.max(...dens, pdf(1), 1.2) * 1.1;
    plot.setLimits([0, 2.5], [0, top]); plot.clear();
    plot.line([[0.8, 0], [1.2, 0], [1.2, top], [0.8, top]], { fill: alpha(C.green, .12), width: 0 });
    plot.axes();
    dens.forEach((v, b) => { if (v > 0) plot.line([[b * w, 0], [(b + 1) * w, 0], [(b + 1) * w, v], [b * w, v]], { fill: alpha(C.base, .55), color: C.base, width: 1 }); });
    plot.fn(pdf, { color: C.orange, width: 2.5, domain: [0.005, 2.5] });
    const inside = ratios.filter((r) => Math.abs(r - 1) <= 0.2).length / ratios.length;
    ui.readout.textContent = `k = ${k}, d = ${dsel.get()}: ratios between ${fmt(Math.min(...ratios))} and ${fmt(Math.max(...ratios))};  ` +
      `${fmt(100 * inside)} % of the pairs within ±20 %   (theory: E[r] = 1, Var[r] = 2/k = ${fmt(2 / k)})`;
  }
  prepare(); draw();
}
