// The classification pipeline (slides "Lecture Topics", "The Pipeline Today"): a recorded signal f is preprocessed
// (moving average -> h), mapped to a feature vector c = (estimated frequency, amplitude) and classified by a
// nearest-class-mean rule that was trained on 2 x 15 recorded training patterns.
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, select, rng, fmt, alpha } = PR;
  const sel = (...a) => { const s = PR.select(...a); s.set(a[3]); return s; };   // select with its initial value set
  const ui = layout(el, {
    title: 'Signal f → preprocessing h → features c → class Ω_κ',
    caption: 'Two classes of patterns: Ω₁ low tones (2-4 Hz, blue) and Ω₂ high tones (6-9 Hz, orange), random amplitude. ' +
      'Left: recorded signal f (gray) and preprocessed signal h (blue). Right: feature space with the 30 training patterns ' +
      '(processed with the same pipeline), the class means (rings) and the nearest-mean boundary; the black star is the new pattern.',
  });
  const sig = new Plot(ui.stage, { width: 400, height: 240, xlim: [0, 1], ylim: [-2.6, 2.6], xlabel: 't in s', ylabel: 'f(t), h(t)' });
  const feat = new Plot(ui.stage, { width: 320, height: 240, xlim: [0, 16], ylim: [0, 2.4], xlabel: 'c₁ frequency (Hz)', ylabel: 'c₂ amplitude' });
  const N = 200;                                  // 200 samples per second
  const r0 = rng(11);
  // a pattern: class, frequency, amplitude, phase and a fixed unit-noise vector (scaled by the noise slider)
  const make = (r, k) => ({ k, f: k === 0 ? r.uniform(2, 4) : r.uniform(6, 9), A: r.uniform(0.6, 1.5), ph: r.uniform(0, 6.28), e: Array.from({ length: N }, () => r.normal()) });
  const train = []; for (let i = 0; i < 15; i++) { train.push(make(r0, 0)); train.push(make(r0, 1)); }
  const rq = rng(5);
  let cur = make(rq, 0);
  const noise = slider(ui.controls, 'noise σ', { min: 0, max: 1, step: 0.05, value: 0.3 }, draw);
  const win = slider(ui.controls, 'smoothing window', { min: 1, max: 21, step: 2, value: 7, format: (v) => v.toFixed(0) + ' samples' }, draw);
  const cls = sel(ui.controls, 'record', [['0', 'Ω₁ low tone'], ['1', 'Ω₂ high tone']], '0');
  button(ui.controls, 'Record new pattern', () => { cur = make(rq, +cls.get()); draw(); });

  const record = (p) => Array.from({ length: N }, (_, i) => p.A * Math.sin(2 * Math.PI * p.f * i / N + p.ph) + noise.get() * p.e[i]);
  function smooth(f) {                            // moving average (preprocessing: signal in, signal out)
    const w = win.get(), h = (w - 1) / 2;
    return f.map((_, i) => { let s = 0, n = 0; for (let j = i - h; j <= i + h; j++) if (j >= 0 && j < N) { s += f[j]; n++; } return s / n; });
  }
  function features(h) {                          // c = (zero crossings / 2 per second, sqrt(2) * RMS)
    const mean = h.reduce((s, v) => s + v, 0) / N;
    let zc = 0; for (let i = 1; i < N; i++) if ((h[i - 1] - mean) * (h[i] - mean) < 0) zc++;
    const rms = Math.sqrt(h.reduce((s, v) => s + (v - mean) ** 2, 0) / N);
    return [zc / 2, Math.SQRT2 * rms];
  }
  function draw() {
    const T = train.map((p) => [...features(smooth(record(p))), p.k]);
    const mu = [0, 1].map((k) => { const S = T.filter((t) => t[2] === k); return [S.reduce((s, t) => s + t[0], 0) / S.length, S.reduce((s, t) => s + t[1], 0) / S.length]; });
    const w = [mu[1][0] - mu[0][0], mu[1][1] - mu[0][1]], b = -(w[0] * (mu[0][0] + mu[1][0]) + w[1] * (mu[0][1] + mu[1][1])) / 2;
    const decide = (c) => (w[0] * c[0] + w[1] * c[1] + b > 0 ? 1 : 0);
    const f = record(cur), h = smooth(f), c = features(h), y = decide(c);
    sig.clear().axes();
    sig.line(f.map((v, i) => [i / N, v]), { color: C.gray, width: 1 });
    sig.line(h.map((v, i) => [i / N, v]), { color: C.base, width: 2.5 });
    feat.clear();
    feat.field((u, v) => alpha(PR.CLASS[decide([u, v])], 0.12), 6);
    feat.axes();
    feat.hyperplane(w, b, { color: C.black, width: 2 });
    const cl = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
    for (const t of T) feat.point(cl(t[0], 0, 16), cl(t[1], 0, 2.4), { color: PR.CLASS[t[2]], shape: t[2] ? 's' : 'o', r: 4 });
    mu.forEach((m, k) => feat.point(m[0], m[1], { color: PR.CLASS[k], shape: 'ring', r: 8 }));
    feat.point(cl(c[0], 0, 16), cl(c[1], 0, 2.4), { color: C.black, shape: 'x', r: 7, label: 'c' });
    const terr = T.filter((t) => decide(t) !== t[2]).length;
    ui.readout.textContent = `true: Ω${cur.k + 1} (${fmt(cur.f)} Hz, amplitude ${fmt(cur.A)});  c = (${fmt(c[0])} Hz, ${fmt(c[1])})  →  ` +
      `decision Ω${y + 1} ${y === cur.k ? '(correct)' : '(wrong)'};  training errors ${terr} of 30`;
  }
  draw();
}
