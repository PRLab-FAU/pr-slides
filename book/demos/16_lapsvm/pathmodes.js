// Why "Laplacian"? (Geek Break 1/3 and 3/3): on a path graph (L f)_i = 2f_i − f_(i−1) − f_(i+1) is a negative second
// difference; the eigenvectors are cosines v_k(i) = cos(πk(i − ½)/n) with λ_k = 2 − 2cos(πk/n), and fᵀLf = Σ λ_k c_k².
export function mount(el, PR) {
  const { C, Plot, layout, slider, button, fmt } = PR;
  const ui = layout(el, {
    title: 'The graph Laplacian of a path: bending and graph Fourier modes',
    caption: 'Left: values f_i on the nodes of a path graph 1 − 2 − … − n (all weights 1); drag the dots. Orange numbers: (L f)_i. ' +
      'Right: f written in the eigenvectors of L, f = Σ c_k v_k (blue bars c_k) and the eigenvalues λ_k (orange dots, the ' +
      '"roughness" of mode k). fᵀLf = Σ λ_k c_k² is small only for slow modes.',
  });
  const F = new Plot(ui.stage, { width: 340, height: 300, xlim: [0.4, 6.6], ylim: [-3.2, 4.2], xlabel: 'node i', ylabel: 'f_i' });
  const S = new Plot(ui.stage, { width: 300, height: 300, xlim: [-0.6, 5.6], ylim: [-4, 4], xlabel: 'mode k' });
  let f = [0, 1, 2, 3, 2, 1];
  for (let i = 0; i < 12; i++) F.draggable(() => (i < f.length ? [i + 1, f[i]] : [-99, -99]), (u, v) => { if (i < f.length) { f[i] = Math.round(v * 10) / 10; draw(); } });
  const ns = slider(ui.controls, 'n nodes', { min: 3, max: 12, step: 1, value: 6, format: (v) => v.toFixed(0) }, (n) => {
    f = Array.from({ length: n }, (_, i) => f[i] ?? 0); draw();
  });
  const ks = slider(ui.controls, 'mode k', { min: 0, max: 11, step: 1, value: 1, format: (v) => v.toFixed(0) }, () => {});
  button(ui.controls, 'f = v_k (mode k)', () => { const n = f.length, k = Math.min(ks.get(), n - 1); f = f.map((_, i) => 2 * Math.cos(Math.PI * k * (i + 0.5) / n)); draw(); });
  button(ui.controls, 'slide example (0, 1, 2, 3, 2, 1)', () => { ns.set(6); f = [0, 1, 2, 3, 2, 1]; draw(); });
  function draw() {
    const n = f.length;
    const Lf = f.map((v, i) => (i > 0 ? v - f[i - 1] : 0) + (i < n - 1 ? v - f[i + 1] : 0));
    const lam = Array.from({ length: n }, (_, k) => 2 - 2 * Math.cos(Math.PI * k / n));
    const c = lam.map((_, k) => { let s = 0, nn = 0; for (let i = 0; i < n; i++) { const v = Math.cos(Math.PI * k * (i + 0.5) / n); s += v * f[i]; nn += v * v; } return s / Math.sqrt(nn); });
    const q = f.reduce((s, v, i) => s + v * Lf[i], 0), qs = lam.reduce((s, l, k) => s + l * c[k] ** 2, 0);
    const lo = Math.min(-1, ...f) - 1.2, hi = Math.max(1, ...f) + 0.8;
    F.setLimits([0.4, n + 0.6], [lo, hi]);
    F.clear().axes({ origin: true, xticks: f.map((_, i) => i + 1) });
    for (let i = 0; i + 1 < n; i++) F.line([[i + 1, lo + 0.75], [i + 2, lo + 0.75]], { color: C.gray, width: 2 });
    F.line(f.map((v, i) => [i + 1, v]), { color: C.base, width: 2 });
    f.forEach((v, i) => {
      F.point(i + 1, v, { color: C.base });
      F.point(i + 1, lo + 0.75, { color: C.gray, r: 4 });
      F.text(i + 1, lo + 0.35, fmt(Lf[i], 2), { align: 'center', color: C.orange, size: 11 });
    });
    const cm = Math.max(2.2, ...c.map(Math.abs)) * 1.1;
    S.setLimits([-0.6, n - 0.4], [-cm, cm]);
    S.clear().axes({ origin: true, xticks: lam.map((_, k) => k) });
    c.forEach((v, k) => {
      S.line([[k - 0.3, 0], [k + 0.3, 0], [k + 0.3, v], [k - 0.3, v]], { color: C.light, width: 0, fill: C.light });
      S.point(k, lam[k], { color: C.orange, r: 4 });
    });
    ui.readout.innerHTML = `fᵀLf = Σ_i f_i (Lf)_i = ${fmt(q, 4)}  =  Σ_k λ_k c_k² = ${fmt(qs, 4)}<br>` +
      `λ_k = 2 − 2cos(πk/${n}): ${lam.map((l) => fmt(l, 3)).join(', ')}`;
  }
  draw();
}
