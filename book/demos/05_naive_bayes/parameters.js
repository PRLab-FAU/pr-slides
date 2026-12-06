// Parameters per Gaussian class vs. dimension (slides "Three Dependency Graphs", "An Example: Naive Bayes and
// Gaussians" and the "pattern ladder" 2d -> 3d-1 -> d + d(d+1)/2).
export function mount(el, PR) {
  const { C, Plot, layout, slider, checkbox, legend, fmt, bars, column } = PR;
  const ui = layout(el, {
    title: 'How many parameters does one Gaussian class need?',
    caption: 'Orange: full covariance d + d(d+1)/2. Green: first-order dependency (tridiagonal precision matrix) 3d − 1. ' +
      'Blue: naive Bayes (diagonal covariance) 2d. Move d and the number m of training samples per class. Right: the ' +
      'parameters per class at the current d; gray dashed: the m training samples per class.',
  });
  const left = PR.h('div', {}); ui.stage.append(left);
  const plot = new Plot(left, { width: 460, height: 320, xlim: [0, 200], ylim: [0, 21000], xlabel: 'd', ylabel: 'parameters' });
  legend(left, [[C.orange, 'full', '-'], [C.green, 'first order', '-'], [C.base, 'naive Bayes', '-']]);
  const pb = bars(column(ui.stage), { width: 300, height: 320, ylabel: 'parameters per class', format: (v) => fmt(v, 6) });
  const d = slider(ui.controls, 'dimension d', { min: 1, max: 200, step: 1, value: 100 }, draw);
  const m = slider(ui.controls, 'samples per class m', { min: 2, max: 400, step: 1, value: 50 }, draw);
  const logs = checkbox(ui.controls, 'log₁₀ scale', false, draw);
  const full = (n) => n + n * (n + 1) / 2, first = (n) => 3 * n - 1, nb = (n) => 2 * n;
  function draw() {
    const L = logs.get(), tr = (v) => (L ? Math.log10(Math.max(v, 1)) : v);
    plot.setLimits([0, 200], L ? [0, 4.5] : [0, 21000]);
    plot.ylabel = L ? 'log₁₀ parameters' : 'parameters';
    plot.clear(); plot.axes();
    const D = d.get(), M = m.get();
    const curve = (f, color) => plot.line(PR.linspace(1, 200, 200).map((x) => [x, tr(f(x))]), { color, width: 2.5 });
    curve(full, C.orange); curve(first, C.green); curve(nb, C.base);
    plot.line([[0, tr(M)], [200, tr(M)]], { color: C.gray, width: 1.5, dash: [5, 4] });
    plot.text(4, tr(M), `m = ${M} samples`, { color: C.gray, baseline: 'bottom' });
    plot.line([[D, plot.ylim[0]], [D, plot.ylim[1]]], { color: C.black, width: 1, dash: [3, 3] });
    for (const [f, c] of [[full, C.orange], [first, C.green], [nb, C.base]]) plot.point(D, tr(f(D)), { color: c, r: 4 });
    const over = (v) => (v > M ? '> m' : '');
    pb.update([
      { label: 'full', value: full(D), color: C.orange, sub: over(full(D)) },
      { label: 'first order', value: first(D), color: C.green, sub: over(first(D)) },
      { label: 'naive Bayes', value: nb(D), color: C.base, sub: over(nb(D)) },
    ]);
    const P = pb.plot;
    if (M < P.ylim[1]) { P.line([[0, M], [3, M]], { color: C.gray, width: 1.5, dash: [5, 4] }); P.tag(3, M, `m = ${M}`, { align: 'right', baseline: 'bottom', color: C.gray, size: 10 }); }
    else P.tag(3, P.ylim[1], `m = ${M} (above)`, { align: 'right', baseline: 'top', color: C.gray, size: 10 });
    ui.readout.textContent = M <= D ? `m ≤ d: the estimated full covariance has rank ≤ m − 1 < d and is singular` : '';
  }
  draw();
}
