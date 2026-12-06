// Digitization (slides "The Pipeline Today", "Feature Extraction"): sampling with rate f_s and quantization with
// b bits. The reconstruction from the samples (sinc interpolation) shows aliasing when f_s is below twice the highest
// frequency of the signal (here 5 Hz).
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, legend, fmt, column, trace } = PR;
  const ui = layout(el, {
    title: 'Sampling and quantization of a signal',
    caption: 'Gray: the analog signal f(t) = 0.8 sin(2π·2t) + 0.3 sin(2π·5t + 1) (highest frequency 5 Hz). Blue dots: the ' +
      'digital samples (sampled every 1/f_s seconds, rounded to one of 2^b levels, thin gray lines). Orange: the signal ' +
      'reconstructed from the samples by sinc interpolation. Right, top: RMS quantization error for every number of bits ' +
      '(dashed: theory Δ/√12); bottom: largest reconstruction error for every sampling rate -- below 2·5 Hz ' +
      '(dotted) aliasing makes it large (both log scales).',
  });
  const left = column(ui.stage), right = column(ui.stage);
  const plot = new Plot(left, { width: 440, height: 290, xlim: [0, 1], ylim: [-1.3, 1.3], xlabel: 't in s', ylabel: 'f(t)' });
  const qT = trace(right, { width: 300, height: 150, xlabel: 'bits b', ylabel: 'RMS quantization error', log: true });
  const rT = trace(right, { width: 300, height: 150, xlabel: 'f_s (Hz)', ylabel: 'max. reconstruction error', log: true });
  legend(left, [[C.gray, 'analog signal', '-'], [C.base, 'quantized samples'], [C.orange, 'reconstruction', '-']]);
  const fs = slider(ui.controls, 'sampling rate f_s', { min: 2, max: 60, step: 1, value: 24, format: (v) => v.toFixed(0) + ' Hz' }, draw);
  const bits = slider(ui.controls, 'bits b', { min: 1, max: 8, step: 1, value: 3, format: (v) => v.toFixed(0) }, draw);
  const rec = checkbox(ui.controls, 'show reconstruction', true, draw);
  const lev = checkbox(ui.controls, 'show quantization levels', true, draw);
  const f = (t) => 0.8 * Math.sin(2 * Math.PI * 2 * t) + 0.3 * Math.sin(2 * Math.PI * 5 * t + 1);
  const R = 1.2;                                     // quantizer range [-R, R]
  const quantizer = (L) => { const D = 2 * R / L; return (v) => -R + (Math.min(L - 1, Math.max(0, Math.floor((v + R) / D))) + 0.5) * D; };   // mid-rise
  const sinc = (x) => (Math.abs(x) < 1e-9 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));
  // samples on a longer interval, so that the sinc interpolation in [0, 1] is not disturbed by the borders
  const samples = (T, q) => { const S = []; for (let n = Math.ceil(-3 / T); n * T <= 4; n++) S.push([n * T, q(f(n * T))]); return S; };
  const recon = (S, T) => (t) => S.reduce((s, [tn, v]) => s + v * sinc((t - tn) / T), 0);
  const recCache = {};   // max. reconstruction error over f_s = 2..60 Hz, per number of bits
  function recCurve(b) {
    if (recCache[b]) return recCache[b];
    const q = quantizer(2 ** b), out = [];
    for (let F = 2; F <= 60; F++) { const T = 1 / F, r = recon(samples(T, q), T); let mx = 0; for (let i = 0; i <= 100; i++) mx = Math.max(mx, Math.abs(r(i / 100) - f(i / 100))); out.push([F, mx]); }
    return (recCache[b] = out);
  }
  function rmsQ(T, L) { const q = quantizer(L); let se = 0, n = 0; for (let k = 0; k * T <= 1; k++) { const t = k * T; se += (q(f(t)) - f(t)) ** 2; n++; } return Math.sqrt(se / n); }
  function draw() {
    const T = 1 / fs.get(), L = 2 ** bits.get(), D = 2 * R / L, q = quantizer(L);
    const S = samples(T, q), r = recon(S, T);
    plot.clear();
    if (lev.get() && L <= 64) for (let k = 0; k < L; k++) { const y = -R + (k + 0.5) * D; plot.line([[0, y], [1, y]], { color: '#e6e6e6', width: 1 }); }
    plot.axes({ origin: true, grid: false });
    plot.fn(f, { color: C.gray, width: 2 });
    let maxErr = 0, se = 0, ns = 0;
    if (rec.get()) {
      const pts = [];
      for (let i = 0; i <= 300; i++) { const t = i / 300, v = r(t); pts.push([t, v]); maxErr = Math.max(maxErr, Math.abs(v - f(t))); }
      plot.line(pts, { color: C.orange, width: 2 });
    }
    for (const [t, v] of S) if (t >= 0 && t <= 1) {
      plot.line([[t, 0], [t, v]], { color: C.light, width: 1 });
      plot.point(t, v, { color: C.base, r: 3.5 });
      se += (v - f(t)) ** 2; ns++;
    }
    if (fs.get() < 10) plot.tag(1, 1.3, 'f_s < 2·5 Hz: aliasing', { color: C.red, align: 'right', baseline: 'top', size: 12, border: C.red });
    // ---- quantization error over the bits, reconstruction error over the sampling rate
    const BS = [1, 2, 3, 4, 5, 6, 7, 8];
    qT.update([{ points: BS.map((b) => [b, rmsQ(T, 2 ** b)]), color: C.base }, { points: BS.map((b) => [b, 2 * R / 2 ** b / Math.sqrt(12)]), color: C.gray, dash: [4, 3] }], { xlim: [1, 8], mark: bits.get() });
    qT.plot.tag(8, qT.plot.ylim[1], `b = ${bits.get()}: ${fmt(Math.sqrt(se / Math.max(ns, 1)))} (Δ/√12 = ${fmt(D / Math.sqrt(12))})`, { align: 'right', baseline: 'top', size: 10 });
    const rc = recCurve(bits.get());
    rT.update([{ points: rc, color: C.orange }], { xlim: [2, 60], mark: fs.get() });
    const [ry0, ry1] = rT.plot.ylim;
    rT.plot.line([[10, ry0], [10, ry1]], { color: C.gray, width: 1, dash: [1, 3] });
    rT.plot.tag(60, ry1, `f_s = ${fs.get()} Hz: ${fmt(rc[fs.get() - 2][1], 2)}`, { align: 'right', baseline: 'top', size: 10 });
    ui.readout.textContent = `${ns} samples in 1 s, ${L} levels of height Δ = ${fmt(D)}`;
  }
  draw();
}
