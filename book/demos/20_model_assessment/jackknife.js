// The jackknife (slides "Jackknife", Geek Break "Jackknife (1/3)-(3/3)", "Jackknife (cont.)"): leave-one-out estimates
// φ_{m-1}(X_(i)), pseudovalues PS_i = m φ_m(X) − (m−1) φ_{m-1}(X_(i)), their mean μ_PS (bias-corrected estimate) and
// variance σ²_PS / m. Slide sample X = (1, 2, 4, 5, 7, 11).
export function mount(el, PR) {
  const { C, Plot, layout, select, button, fmt } = PR;
  const ui = layout(el, {
    title: 'Leave one out, extrapolate: jackknife pseudovalues',
    caption: 'Top: the sample (drag the dots, click to add one). Bottom, per left-out sample i: the leave-one-out estimate ' +
      'φ_{m−1}(X_(i)) (blue dots) and the pseudovalue PS_i (orange squares); black line: φ_m(X) on all samples, orange dashed: ' +
      'the jackknife estimate μ_PS. The pseudovalues are written next to their squares.',
  });
  const T = new Plot(ui.stage, { width: 460, height: 110, xlim: [-1, 14], ylim: [-1, 1], xlabel: 'x', margin: 24 });
  const B = new Plot(ui.stage, { width: 460, height: 260, xlim: [0.3, 6.7], ylim: [0, 45], xlabel: 'left-out sample i', ylabel: 'value' });
  const est = select(ui.controls, 'estimator φ_m', [['var', 'variance with 1/m'], ['mean', 'mean']], 'var', draw); est.set('var');
  const SLIDE = [1, 2, 4, 5, 7, 11];
  let X = [...SLIDE];
  button(ui.controls, 'Slide sample', () => { X = [...SLIDE]; draw(); });
  button(ui.controls, 'Remove last', () => { if (X.length > 3) X.pop(); draw(); });
  X.forEach((_, i) => T.draggable(() => [X[i] ?? -99, 0], (x) => { X[i] = Math.round(x * 10) / 10; draw(); }));
  T.onClick((x) => { if (X.length < 12) { X.push(Math.round(x * 10) / 10); const i = X.length - 1; T.draggable(() => [X[i] ?? -99, 0], (u) => { X[i] = Math.round(u * 10) / 10; draw(); }); draw(); } });
  const mean = (v) => v.reduce((s, a) => s + a, 0) / v.length;
  const phi = (v) => (est.get() === 'mean' ? mean(v) : mean(v.map((a) => (a - mean(v)) ** 2)));
  function draw() {
    const m = X.length, pm = phi(X);
    const loo = X.map((_, i) => phi(X.filter((_, j) => j !== i)));
    const ps = loo.map((l) => m * pm - (m - 1) * l);
    const mu = mean(ps), s2 = ps.reduce((s, p) => s + (p - mu) ** 2, 0) / (m - 1);
    T.clear().axes({ grid: false, yticks: [] });
    X.forEach((x, i) => T.point(x, 0, { color: C.base, r: 6, label: String(i + 1) }));
    const all = [...loo, ...ps, pm];
    const lo = Math.min(0, ...all), hi = Math.max(...all) * 1.18 + 1e-9;
    B.setLimits([0.3, m + 0.7], [lo, hi]);
    B.clear().axes({ xticks: X.map((_, i) => i + 1) });
    B.line([[0.3, pm], [m + 0.7, pm]], { color: C.black, width: 1.5 });
    B.line([[0.3, mu], [m + 0.7, mu]], { color: C.orange, width: 1.5, dash: [5, 4] });
    loo.forEach((l, i) => { B.line([[i + 1, l], [i + 1, ps[i]]], { color: C.lightgray, width: 1 }); B.point(i + 1, l, { color: C.base }); B.point(i + 1, ps[i], { color: C.orange, shape: 's' }); });
    ps.forEach((p, i) => B.tag(i + 1.12, p, fmt(p, 3), { size: 10, color: C.orange }));
    const xr = m + 0.68, far = pm > mu ? 'bottom' : 'top';
    B.tag(xr, pm, `φ_m(X) = ${fmt(pm, 4)}`, { align: 'right', baseline: far, size: 10 });
    B.tag(xr, mu, `μ_PS = ${fmt(mu, 4)}`, { align: 'right', baseline: far === 'bottom' ? 'top' : 'bottom', size: 10, color: C.orange });
    const unb = X.reduce((s, a) => s + (a - mean(X)) ** 2, 0) / (m - 1);
    ui.readout.textContent = `m = ${m}:  σ²_PS / m = ${fmt(s2 / m, 3)}` +
      (est.get() === 'var' ? `;  unbiased variance 1/(m−1) Σ (x_i − x̄)² = ${fmt(unb, 4)}` : ';  the pseudovalues are the samples');
  }
  draw();
}
