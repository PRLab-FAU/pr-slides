// Digitization (slides "The Pipeline Today", "Feature Extraction"): sampling with rate f_s and quantization with
// b bits. The reconstruction from the samples (sinc interpolation) shows aliasing when f_s is below twice the highest
// frequency of the signal (here 5 Hz).
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, legend, fmt } = PR;
  const ui = layout(el, {
    title: 'Sampling and quantization of a signal',
    caption: 'Gray: the analog signal f(t) = 0.8 sin(2π·2t) + 0.3 sin(2π·5t + 1) (highest frequency 5 Hz). Blue dots: the ' +
      'digital samples (sampled every 1/f_s seconds, rounded to one of 2^b levels, thin gray lines). Orange: the signal ' +
      'reconstructed from the samples by sinc interpolation.',
  });
  const plot = new Plot(ui.stage, { width: 460, height: 280, xlim: [0, 1], ylim: [-1.3, 1.3], xlabel: 't in s', ylabel: 'f(t)' });
  legend(ui.stage, [[C.gray, 'analog signal', '-'], [C.base, 'quantized samples'], [C.orange, 'reconstruction', '-']]);
  const fs = slider(ui.controls, 'sampling rate f_s', { min: 2, max: 60, step: 1, value: 24, format: (v) => v.toFixed(0) + ' Hz' }, draw);
  const bits = slider(ui.controls, 'bits b', { min: 1, max: 8, step: 1, value: 3, format: (v) => v.toFixed(0) }, draw);
  const rec = checkbox(ui.controls, 'show reconstruction', true, draw);
  const lev = checkbox(ui.controls, 'show quantization levels', true, draw);
  const f = (t) => 0.8 * Math.sin(2 * Math.PI * 2 * t) + 0.3 * Math.sin(2 * Math.PI * 5 * t + 1);
  const R = 1.2;                                     // quantizer range [-R, R]
  function draw() {
    const T = 1 / fs.get(), L = 2 ** bits.get(), D = 2 * R / L;
    const q = (v) => -R + (Math.min(L - 1, Math.max(0, Math.floor((v + R) / D))) + 0.5) * D;   // mid-rise quantizer
    // samples on a longer interval, so that the sinc interpolation in [0, 1] is not disturbed by the borders
    const S = [];
    for (let n = Math.ceil(-3 / T); n * T <= 4; n++) S.push([n * T, q(f(n * T))]);
    const sinc = (x) => (Math.abs(x) < 1e-9 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));
    const r = (t) => S.reduce((s, [tn, v]) => s + v * sinc((t - tn) / T), 0);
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
    const nyq = fs.get() >= 10 ? 'f_s ≥ 2·5 Hz: the samples determine the signal' : 'f_s < 2·5 Hz: aliasing -- the samples fit a different, slower signal';
    ui.readout.textContent = `${ns} samples in 1 s, ${L} levels of height Δ = ${fmt(D)};  RMS quantization error ${fmt(Math.sqrt(se / Math.max(ns, 1)))} ` +
      `(theory Δ/√12 = ${fmt(D / Math.sqrt(12))})` + (rec.get() ? `;  max. reconstruction error ${fmt(maxErr)}` : '') + `  --  ${nyq}`;
  }
  draw();
}
