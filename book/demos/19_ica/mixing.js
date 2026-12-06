// Cocktail-party problem (slides "Cocktail-Party Problem", "Ambiguities of ICA"): two sources s₁(t), s₂(t) are mixed
// by x = A s. With A known, unmixing is solving a linear system; ICA recovers the sources blindly from x alone --
// up to order, sign and scale.
export function mount(el, PR) {
  const { C, Plot, layout, slider, select, la, fmt, alpha, column } = PR;
  const ui = layout(el, {
    title: 'Two sources, two microphones: x = A s',
    caption: 'Top: the sources (blue: a sine "voice", orange: a sawtooth "piano"). Middle: the two microphone signals ' +
      'x₁ (blue) and x₂ (orange). Bottom: the reconstruction -- either with the known A⁻¹ or blindly by ICA (whitening + ' +
      'FastICA with the kurtosis), which only sees x. Right: the overall matrix W A from the sources to the reconstruction ' +
      '(dark = |entry| near 1): one entry per row ≈ ±1, the other ≈ 0 means the sources are back, possibly swapped and with ' +
      'flipped sign. Move the mixing weights a_ij.',
  });
  const N = 300, t = Array.from({ length: N }, (_, i) => i / (N - 1));
  const std = (v) => { const m = v.reduce((s, a) => s + a, 0) / v.length; const sd = Math.sqrt(v.reduce((s, a) => s + (a - m) ** 2, 0) / v.length); return v.map((a) => (a - m) / sd); };
  const S = [std(t.map((u) => Math.sin(2 * Math.PI * 4.3 * u))), std(t.map((u) => 2 * ((7.1 * u + 0.3) % 1) - 1))];
  const opts = { width: 460, height: 120, xlim: [0, 1], ylim: [-3.6, 3.6], margin: 24 };
  const left = column(ui.stage), right = column(ui.stage);
  const P = [new Plot(left, opts), new Plot(left, { ...opts, ylim: [-6, 6] }), new Plot(left, opts)];
  const MP = new Plot(right, { width: 260, height: 240, xlim: [0, 2], ylim: [0, 2], margin: 30 });
  const a = [['a₁₁', 1], ['a₁₂', 0.8], ['a₂₁', 0.7], ['a₂₂', 1]].map(([l, v]) => slider(ui.controls, l, { min: -2, max: 2, step: 0.05, value: v }, draw));
  const mode = select(ui.controls, 'reconstruct with', [['ica', 'ICA (blind)'], ['inv', 'known A⁻¹']], 'ica', draw); mode.set('ica');

  // ICA for 2 x N data: centre, whiten, fixed-point iteration w <- E{x (wᵀx)³} - 3w, second row orthogonal
  function ica(X) {
    const Xc = X.map((r) => { const m = r.reduce((s, v) => s + v, 0) / N; return r.map((v) => v - m); });
    const Sig = [[0, 0], [0, 0]];
    for (let n = 0; n < N; n++) for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) Sig[i][j] += Xc[i][n] * Xc[j][n] / N;
    const { values, vectors } = la.eigSym(Sig);
    if (values[1] < 1e-6 * values[0]) return null;            // singular mixing: both microphones hear the same mix
    const Wh = vectors.map((u, k) => u.map((v) => v / Math.sqrt(values[k])));   // D^(-1/2) Uᵀ
    const Z = [0, 1].map((k) => Xc[0].map((_, n) => Wh[k][0] * Xc[0][n] + Wh[k][1] * Xc[1][n]));
    let w = [Math.cos(0.3), Math.sin(0.3)];
    for (let it = 0; it < 50; it++) {
      const g = [0, 0];
      for (let n = 0; n < N; n++) { const y = w[0] * Z[0][n] + w[1] * Z[1][n], y3 = y * y * y / N; g[0] += Z[0][n] * y3; g[1] += Z[1][n] * y3; }
      const nw = [g[0] - 3 * w[0], g[1] - 3 * w[1]], len = Math.hypot(...nw);
      w = [nw[0] / len, nw[1] / len];
    }
    const W = la.matmul([w, [-w[1], w[0]]], Wh);
    return W;
  }
  function draw() {
    const A = [[a[0].get(), a[1].get()], [a[2].get(), a[3].get()]], det = la.det2(A);
    const X = [0, 1].map((i) => t.map((_, n) => A[i][0] * S[0][n] + A[i][1] * S[1][n]));
    let W = null;
    if (Math.abs(det) > 1e-3) W = mode.get() === 'inv' ? la.inv(A) : ica(X);
    const Y = W ? [0, 1].map((k) => t.map((_, n) => W[k][0] * X[0][n] + W[k][1] * X[1][n])) : null;
    const lines = (Pl, rows, lab) => {
      Pl.clear().axes({ grid: false, yticks: [] });
      rows.forEach((r, k) => Pl.line(r.map((v, n) => [t[n], v]), { color: k ? C.orange : C.base, width: 1.5 }));
      Pl.text(0.01, Pl.ylim[1] * 0.85, lab, { size: 11 });
    };
    lines(P[0], S, 'sources s₁(t), s₂(t)');
    lines(P[1], X, 'microphones x₁(t), x₂(t)');
    if (Y) lines(P[2], Y.map((r) => r.map((v) => Math.max(-3.5, Math.min(3.5, v)))), mode.get() === 'inv' ? 'A⁻¹ x' : 'ICA estimate ŝ = W x');
    else { P[2].clear().axes({ grid: false, yticks: [] }); P[2].text(0.5, 0, 'A is singular: both microphones record the same mixture', { align: 'center', color: C.red }); }
    // the matrix W A as a 2 x 2 grid of shaded cells
    MP.clear();
    MP.text(1, 2.08, 'W A  (rows: ŝ₁, ŝ₂; columns: s₁, s₂)', { align: 'center', baseline: 'bottom', size: 11 });
    if (W) {
      const WA = la.matmul(W, A);
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
        const v = WA[i][j], m = Math.min(1, Math.abs(v)), x0 = j, y0 = 1 - i;
        MP.line([[x0, y0], [x0 + 1, y0], [x0 + 1, y0 + 1], [x0, y0 + 1]], { color: C.gray, width: 1, fill: alpha(C.blue, 0.05 + 0.8 * m) });
        MP.text(x0 + 0.5, y0 + 0.5, fmt(v, 2), { align: 'center', size: 16, color: m > 0.5 ? '#fff' : C.black });
      }
    } else MP.text(1, 1, 'A is singular', { align: 'center', color: C.red });
    ui.readout.textContent = `det A = ${fmt(det)}`;
  }
  draw();
}
