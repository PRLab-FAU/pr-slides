// The smoothness prior of the bias field: zero-mean Gaussian with a banded covariance
// (slide: "Bias Field Model (cont.)").
// Psi_ij = s exp(-(i - j)^2 / (2 l^2)), optionally set to zero for |i - j| > 3 l; draws beta ~ N(0, Psi) via Cholesky.
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, button, checkbox, rng, fmt, alpha, column, trace } = PR;
  const ui = layout(el, {
    title: 'A Gaussian prior that prefers smooth bias fields',
    caption: 'Left: the covariance matrix Ψ_β (n = 100 voxels; dark = strong correlation between voxels i and j). ' +
      'Right: three random bias fields β ~ N(0, Ψ_β) (blue, orange, green) and white noise of the same variance (gray). ' +
      'Below the matrix: the correlation Ψ_ij/s as a function of the distance |i − j| (dots: neighbours and voxels 10 apart). ' +
      'The correlation length l controls how smooth the draws are.',
  });
  const left = column(ui.stage);
  const mat = new Plot(left, { width: 250, height: 250, xlim: [0, 100], ylim: [0, 100], equal: true, xlabel: 'j', ylabel: 'i', margin: 24 });
  const kern = trace(left, { width: 250, height: 150, xlabel: '|i − j|', ylabel: 'correlation' });
  const plot = new Plot(ui.stage, { width: 420, height: 300, xlim: [0, 100], ylim: [-3, 3], xlabel: 'voxel i', ylabel: 'β_i' });
  const sl = slider(ui.controls, 'correlation length l', { min: 1, max: 30, step: 1, value: 15, format: (v) => v.toFixed(0) }, draw);
  const band = checkbox(ui.controls, 'banded (zero for |i − j| > 3l)', true, draw);
  let seed = 1;
  button(ui.controls, 'New draws', () => { seed++; draw(); });
  const n = 100;
  // Cholesky factor of a symmetric positive (semi-)definite matrix, with a small jitter for ill-conditioned kernels
  function chol(A) {
    const L = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j][j];
    }
    return L;
  }
  function draw() {
    const l = sl.get(), banded = band.get();
    const k = (i, j) => (banded && Math.abs(i - j) > 3 * l ? 0 : Math.exp(-((i - j) ** 2) / (2 * l * l)));
    mat.clear();
    mat.field((x, y) => { const v = k(Math.floor(x), 99 - Math.floor(y)); return v > 0.005 ? alpha(C.blue, v) : null; }, 3);
    mat.axes({ grid: false, xticks: [0, 50, 100], yticks: [] });
    // draws use the full (positive definite) Gaussian kernel plus jitter; the banded version is the practical approximation
    const A = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => Math.exp(-((i - j) ** 2) / (2 * l * l)) + (i === j ? 1e-6 : 0)));
    const L = chol(A), r = rng(seed);
    plot.clear(); plot.axes();
    const wn = Array.from({ length: n }, (_, i) => [i, r.normal()]);
    plot.line(wn, { color: C.lightgray, width: 1.2 });
    for (let d = 0; d < 3; d++) {
      const z = Array.from({ length: n }, () => r.normal());
      const b = Array.from({ length: n }, (_, i) => { let s = 0; for (let q = 0; q <= i; q++) s += L[i][q] * z[q]; return [i, Math.max(-3, Math.min(3, s))]; });
      plot.line(b, { color: CLASS[d], width: 2.2 });
    }
    let nz = 0; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (k(i, j) !== 0) nz++;
    // the correlation as a function of the distance, with the values for distance 1 and 10
    kern.update([{ points: Array.from({ length: 51 }, (_, d) => [d, k(0, d)]), color: C.blue }], { xlim: [0, 50], ylim: [0, 1.3] });
    const c1 = k(0, 1), c10 = k(0, 10);
    kern.plot.point(1, c1, { color: C.orange, r: 4 }).point(10, c10, { color: C.orange, r: 4 });
    kern.plot.tag(50, 1.28, `d = 1: ${fmt(c1, 3)},  d = 10: ${fmt(c10, 3)}`, { align: 'right', baseline: 'top', size: 10 });
    ui.readout.textContent = `non-zero entries of Ψ_β: ${nz} of ${n * n}${banded ? ' (banded)' : ''}`;
  }
  draw();
}
