// A 1-D Gaussian mixture and its responsibilities p(k|x)
// (slides: "Gaussian Mixture Models (cont.)", "GMM -- Expectation", "GMM -- Expectation (cont.)").
// Default: the mixture of the slides 0.2 N(20, 6^2) + 0.5 N(40, 15^2) + 0.3 N(70, 8^2).
export function mount(el, PR) {
  const { C, CLASS, Plot, layout, slider, button, select, checkbox, fmt, gaussPdf, alpha, bars, column } = PR;
  const ui = layout(el, {
    title: 'Gaussian mixture: components, density and responsibilities',
    caption: 'Top: weighted components p_k N(x|μ_k, σ_k²) (blue, orange, green) and the mixture p(x) (black dashed). ' +
      'Bottom: the responsibilities p(k|x) stacked -- they always fill 0…1. Click into a plot (or drag the line) to read them off at any x. ' +
      'Pick a component and change its weight, mean and width; the weights are renormalized to sum to 1. ' +
      'Right: the responsibilities at the chosen x, and the normalized weights p_k.',
  });
  const left = column(ui.stage);
  const top = new Plot(left, { width: 460, height: 230, xlim: [0, 100], ylim: [0, 0.02], xlabel: 'x', ylabel: 'p_k N(x)' });
  const bot = new Plot(left, { width: 460, height: 150, xlim: [0, 100], ylim: [0, 1], xlabel: 'x', ylabel: 'p(k|x)' });
  const col = column(ui.stage);
  const rb = bars(col, { width: 300, height: 210, ylabel: 'p(k|x) at the chosen x', ymax: 1.15, format: (v) => v.toFixed(2) });
  const wb = bars(col, { width: 300, height: 160, ylabel: 'weights p_k', ymax: 1.15, format: (v) => v.toFixed(2) });
  const SLIDE = [[0.2, 20, 6], [0.5, 40, 15], [0.3, 70, 8]];
  let comp = SLIDE.map((c) => [...c]), xq = 30;
  const which = select(ui.controls, 'component', [['0', '1 (blue)'], ['1', '2 (orange)'], ['2', '3 (green)']], '1', sync);
  const sw = slider(ui.controls, 'weight (raw)', { min: 0.02, max: 1, step: 0.01, value: 0.5 }, (v) => { comp[+which.get()][0] = v; draw(); });
  const sm = slider(ui.controls, 'mean μ_k', { min: 0, max: 100, step: 0.5, value: 40 }, (v) => { comp[+which.get()][1] = v; draw(); });
  const ss = slider(ui.controls, 'std σ_k', { min: 1, max: 30, step: 0.5, value: 15 }, (v) => { comp[+which.get()][2] = v; draw(); });
  const showC = checkbox(ui.controls, 'show components', true, draw);
  button(ui.controls, 'Slide mixture', () => { comp = SLIDE.map((c) => [...c]); xq = 30; sync(); });
  function sync() { const c = comp[+which.get()]; sw.set(c[0]); sm.set(c[1]); ss.set(c[2]); draw(); }
  top.draggable(() => [xq, 0], (x) => { xq = x; });
  bot.draggable(() => [xq, 0.5], (x) => { xq = x; });
  top.onDrag(draw); bot.onDrag(draw);
  top.onClick((x) => { xq = x; draw(); }); bot.onClick((x) => { xq = x; draw(); });

  function draw() {
    const tot = comp.reduce((s, c) => s + c[0], 0), p = comp.map((c) => c[0] / tot);
    const g = (k, x) => p[k] * gaussPdf(x, comp[k][1], comp[k][2]);
    const mix = (x) => g(0, x) + g(1, x) + g(2, x);
    let ymax = 0;
    for (let x = 0; x <= 100; x += 0.5) ymax = Math.max(ymax, mix(x));
    top.setLimits([0, 100], [0, ymax * 1.4]);
    top.clear(); top.axes();
    if (showC.get()) for (let k = 0; k < 3; k++) top.fn((x) => g(k, x), { color: CLASS[k], width: 2 });
    top.fn(mix, { color: C.black, width: 2.5, dash: showC.get() ? [6, 4] : null });
    top.line([[xq, 0], [xq, ymax * 1.4]], { color: C.gray, width: 1.5 });
    // stacked responsibilities
    bot.clear();
    const xs = []; for (let x = 0; x <= 100; x += 0.5) xs.push(x);
    const resp = (x) => { const v = [g(0, x), g(1, x), g(2, x)], s = v[0] + v[1] + v[2]; return s > 0 ? v.map((a) => a / s) : [1 / 3, 1 / 3, 1 / 3]; };
    const R = xs.map(resp);
    let low = xs.map(() => 0);
    for (let k = 0; k < 3; k++) {
      const up = low.map((l, i) => l + R[i][k]);
      const poly = xs.map((x, i) => [x, up[i]]).concat(xs.map((x, i) => [x, low[i]]).reverse());
      bot.line(poly, { color: CLASS[k], width: 0, fill: alpha(CLASS[k], 0.7) });
      low = up;
    }
    bot.axes({ grid: false });
    bot.line([[xq, 0], [xq, 1]], { color: C.black, width: 2 });
    const r = resp(xq);
    top.tag(xq, ymax * 1.4, `x = ${fmt(xq, 3)}: p(x) = ${fmt(mix(xq), 3)}`, { align: xq > 60 ? 'right' : 'left', baseline: 'top', size: 11 });
    rb.update(r.map((v, k) => ({ label: `p(${k + 1}|x)`, value: v, color: CLASS[k] })));
    wb.update(p.map((v, k) => ({ label: `p${'₁₂₃'[k]}`, value: v, color: CLASS[k] })));
    ui.readout.textContent = '';
  }
  draw();
}
